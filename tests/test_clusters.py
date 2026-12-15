"""Tests of deja_lu.clusters, the reader of a clustering run, on the small synthetic
corpus of ``test_retrieval`` (known reuse relations): the edges of a document, the
clusters (``Cluster`` / ``Member`` objects), the exact bounds and texts, the lookup
of a cluster by id, and the statistics of a run.
"""

import json
import os
import shutil

import numpy as np
import pytest
from test_clustering import PARAMS, index_dir  # noqa: F401  (index_dir is a fixture)
from test_retrieval import CHARS_PER_TOKEN, PASSAGE_OFFSETS, SMALL_DOCS, UNRELATED, WINDOW, exact_token_span

from deja_lu import clustering, clusters, index_builder
from deja_lu.clustering import EDGE_DTYPE, ClusteringParams, read_edges, run_clustering
from deja_lu.clusters import Cluster, ClusteringResults, Member


@pytest.fixture(scope="module")
def results(index_dir, tmp_path_factory):  # noqa: F811
    out = str(tmp_path_factory.mktemp("results") / "edges")
    run_clustering(index_dir, out, PARAMS, n_workers=1)
    with ClusteringResults.read_from_dir(out) as results:
        yield results


def as_dicts(cluster_list, **options):
    return [c.to_dict(**options) for c in cluster_list]


def test_results_read_the_run_and_its_index(results, index_dir, tmp_path):  # noqa: F811
    assert results.params == PARAMS and os.path.samefile(results.index_dir, index_dir)
    assert results.index.num_documents == len(SMALL_DOCS)
    assert results.edges.dtype == EDGE_DTYPE and len(results.edges) == len(read_edges(results.out_dir))
    # The index can be given explicitly (e.g. after a move); a missing one is reported.
    with ClusteringResults.read_from_dir(results.out_dir, index_dir=index_dir) as same:
        assert same.edges.tolist() == results.edges.tolist()
    with pytest.raises(ValueError, match="pass index_dir"):
        ClusteringResults.read_from_dir(results.out_dir, index_dir=str(tmp_path / "nowhere"))
    # The names are read into memory by default, or left memory-mapped: same answers.
    with ClusteringResults.read_from_dir(results.out_dir, names_in_memory=False) as mapped:
        assert as_dicts(mapped.iter_clusters()) == as_dicts(results.iter_clusters())


def test_results_edges_of_a_document(results):
    ids = {name: results.index.doc_id(name) for name, _ in SMALL_DOCS}
    hub = min(PASSAGE_OFFSETS, key=ids.get)
    # The sorted copy: every edge of the run, by (doc1, doc1_start, doc2), memory-mapped.
    raw = read_edges(results.out_dir)
    assert results.edges.tolist() == raw[np.lexsort((raw["doc2"], raw["doc1_start"], raw["doc1"]))].tolist()
    assert isinstance(results.edges, np.memmap)
    for name in PASSAGE_OFFSETS:
        edges = results.get_edges(name)
        assert all(list(e) == list(clustering.EDGE_FIELDS) for e in edges)
        assert all(name in (e["doc1"], e["doc2"]) for e in edges)
        assert all(e["doc1_start"] < e["doc1_end"] and e["doc2_start"] < e["doc2_end"] and e["score"] > 0 for e in edges)
        assert all(type(e[f]) is int for e in edges for f in clustering.EDGE_FIELDS[2:-1]) and all(type(e["score"]) is float for e in edges)
        expected = {(int(e["doc2"]), int(e["doc1"])) for e in results.edges if ids[name] in (int(e["doc1"]), int(e["doc2"]))}
        assert {(ids[e["doc2"]], ids[e["doc1"]]) for e in edges} == expected
        assert len(edges) == len(expected)
        keys = [(ids[e["doc1"]], e["doc1_start"], ids[e["doc2"]]) for e in edges]
        assert keys == sorted(keys)
        if name != hub:  # every copy is linked to the hub of the passage
            assert hub in {e["doc1"] for e in edges}
    # The hub is doc1 of every edge of the passage; an unrelated document has none.
    assert all(e["doc1"] == hub for e in results.get_edges(hub)) or hub in {"orig", "twin"}
    for name in UNRELATED:
        assert results.get_edges(name) == []
    with pytest.raises(KeyError):
        results.get_edges("no-such-document")
    # Every edge, streamed in the order of the sorted copy, whatever the batch size.
    every = list(results.iter_all_edges())
    assert len(every) == len(results.edges)
    assert [e["doc1"] for e in every] == results.index.doc_names(results.edges["doc1"])
    assert [e["doc2"] for e in every] == results.index.doc_names(results.edges["doc2"])
    for batch_size in (1, 2, 3):
        assert list(results.iter_all_edges(batch_size=batch_size)) == every
    with pytest.raises(ValueError):
        next(results.iter_all_edges(batch_size=0))
    # The edges of a document are those of the whole set that it is part of.
    for name, _ in SMALL_DOCS:
        assert results.get_edges(name) == [e for e in every if name in (e["doc1"], e["doc2"])]
    # The whole-run DataFrame forms are gone; a table of a selection is one call away.
    assert not hasattr(results, "get_all_edges") and not hasattr(results, "to_frame")


def test_results_clusters_group_the_edges_by_passage(results, tmp_path):
    ids = {name: results.index.doc_id(name) for name, _ in SMALL_DOCS}
    objects = list(results.iter_clusters())
    assert all(isinstance(c, Cluster) for c in objects)
    clusters = as_dicts(objects)
    for batch_size in (1, 2, 3):  # batches end with the last edge of a representative
        assert list(results.iter_clusters(batch_size=batch_size)) == objects
        assert as_dicts(results.iter_clusters(batch_size=batch_size)) == clusters
    with pytest.raises(TypeError):
        results.get_clusters()  # every cluster of the run: iter_clusters
    with pytest.raises(TypeError):
        results.get_clusters("quote-a", include_texts=True)  # the options are those of get_members
    assert len(clusters) >= 2  # the passage star (merged with the twins' whole document when a twin is its hub), the pair
    for c in clusters:
        rep = c["docs"][0]
        assert c["representative"] == rep["id"] and (rep["start"], rep["end"]) == (c["start"], c["end"])
        assert c["id"] == f"c{ids[rep['id']]}_{c['start']}"
        assert rep["score"] == max(d["score"] for d in c["docs"][1:])
        for d in c["docs"]:
            assert d["start"] < d["end"] and d["score"] > 0 and set(d) == {"id", "start", "end", "score"}
            assert ids[d["id"]] >= ids[rep["id"]]
        # The members are exactly the edges of the representative over that region.
        assert len(c["docs"]) - 1 == np.count_nonzero(
            (results.edges["doc1"] == ids[rep["id"]]) & (results.edges["doc1_start"] < c["end"]) & (results.edges["doc1_end"] > c["start"])
        )
    # Every edge belongs to exactly one cluster.
    assert sum(len(c["docs"]) - 1 for c in clusters) == len(results.edges)
    # The passage: one cluster around its hub holding every other copy...
    hub = min(PASSAGE_OFFSETS, key=ids.get)
    passage = [c for c in clusters if c["representative"] == hub and PASSAGE_OFFSETS[hub] * CHARS_PER_TOKEN <= c["start"] < (PASSAGE_OFFSETS[hub] + 40) * CHARS_PER_TOKEN]
    if hub in ("orig", "twin"):  # the twins' whole-document cluster contains the passage
        passage = [c for c in clusters if c["representative"] == hub]
    assert len(passage) == 1
    members = {d["id"] for d in passage[0]["docs"]}
    assert set(PASSAGE_OFFSETS) <= members
    # ...and the twins' whole document is a cluster of its own when the hub is a quote.
    first = min(("orig", "twin"), key=ids.get)
    if hub != first:
        whole = [c for c in clusters if c["representative"] == first and c["start"] < WINDOW * CHARS_PER_TOKEN]
        assert len(whole) == 1 and {d["id"] for d in whole[0]["docs"]} == {"orig", "twin"}
    # The clusters of one document: as representative or as member.
    for name in list(PASSAGE_OFFSETS) + ["pair-b"]:
        own = results.get_clusters(name)
        assert own and all(name in c for c in own)
        assert own == [c for c in objects if name in c]
        assert as_dicts(own) == [c for c in clusters if any(d["id"] == name for d in c["docs"])]
    assert results.get_clusters("solo-1") == []
    # Written as JSONL, one line per cluster.
    path = str(tmp_path / "clusters.jsonl")
    assert results.write_clusters(path) == len(clusters)
    with open(path, "rb") as f:
        rows = [json.loads(line) for line in f]
    assert rows == json.loads(json.dumps(clusters))


def test_cluster_objects_and_their_members(results):
    ids = {name: results.index.doc_id(name) for name, _ in SMALL_DOCS}
    for c in results.iter_clusters():
        assert c.size == len(c) == len(c.edges) + 1 and c.edges.dtype == EDGE_DTYPE
        assert c.representative_id == ids[c.representative] and c.id == f"c{c.representative_id}_{c.start}"
        assert c.score == float(c.edges["score"].max()) and c.end == int(c.edges["doc1_end"].max())
        assert c.member_names == [c.representative] + results.index.doc_names(c.edges["doc2"])
        assert all(name in c for name in c.member_names) and "solo-1" not in c
        assert c.id in repr(c) and c.representative in repr(c)
        members = c.get_members()
        assert all(isinstance(m, Member) for m in members) and [m.name for m in members] == c.member_names
        assert [m.is_representative for m in members] == [True] + [False] * (c.size - 1)
        assert (members[0].start, members[0].end, members[0].score) == (c.start, c.end, c.score)
        assert all(m.exact_start is None and m.text is None and m.passage is None for m in members)
        assert c.to_dict()["docs"] == [m.to_dict() for m in members]
        assert hash(c) == hash(c.id)


def test_get_cluster_by_id(results):
    every = list(results.iter_clusters())
    for c in every:
        assert results.get_cluster(c.id) == c
        assert results.get_cluster(c.id).to_dict() == c.to_dict()
        with pytest.raises(KeyError):
            results.get_cluster(f"c{c.representative_id}_{c.start + 1}")
    for bad in ("nonsense", "c1_2x", "c_3", f"c{results.index.num_documents + 5}_0", "", "123_4"):
        with pytest.raises(KeyError):
            results.get_cluster(bad)
    solo = results.index.doc_id("solo-1")
    with pytest.raises(KeyError):
        results.get_cluster(f"c{solo}_0")


def test_results_settle_exact_bounds_and_attach_texts(results, tmp_path):
    docs = dict(SMALL_DOCS)
    texts = {name: " ".join(tokens) for name, tokens in SMALL_DOCS}
    edge_fields, exact_fields, text_fields = (list(f) for f in (clustering.EDGE_FIELDS, clusters.EXACT_FIELDS, clusters.TEXT_FIELDS))
    plain = results.get_edges("quote-a")
    full = results.get_edges("quote-a", include_exact_bounds=True, include_texts=True)
    assert len(full) == len(plain) > 0
    for e, p in zip(full, plain):
        assert list(e) == edge_fields + exact_fields + text_fields and {f: e[f] for f in edge_fields} == p
        a, b = e["doc1"], e["doc2"]
        assert e["doc1_text"] == texts[a] and e["doc2_text"] == texts[b]
        assert e["doc1_exact_start"] <= e["doc1_start"] < e["doc1_end"] <= e["doc1_exact_end"]
        assert e["doc2_exact_start"] <= e["doc2_start"] < e["doc2_end"] <= e["doc2_exact_end"]
        # The passages are the same words, cut at the exact bounds...
        assert e["doc1_passage"] == texts[a][e["doc1_exact_start"] : e["doc1_exact_end"]]
        assert e["doc2_passage"] == texts[b][e["doc2_exact_start"] : e["doc2_exact_end"]] == e["doc1_passage"]
        # ...which are those of the copied passage, extended over any equal neighbour.
        expected = exact_token_span(docs[a], docs[b], PASSAGE_OFFSETS[a], PASSAGE_OFFSETS[b], 40)
        assert (e["doc1_exact_start"], e["doc1_exact_end"], e["doc2_exact_start"], e["doc2_exact_end"]) == expected
    # Each option on its own; the passage then follows the recorded bounds.
    for e in results.get_edges("quote-a", include_texts=True):
        assert list(e) == edge_fields + text_fields
        assert e["doc1_passage"] == texts[e["doc1"]][e["doc1_start"] : e["doc1_end"]]
        assert e["doc2_passage"] == texts[e["doc2"]][e["doc2_start"] : e["doc2_end"]]
    assert all(list(e) == edge_fields + exact_fields for e in results.get_edges("quote-a", include_exact_bounds=True))
    assert results.get_edges("solo-1", include_exact_bounds=True, include_texts=True) == []
    # Every edge, streamed in batches of any size, settled alike.
    every = list(results.iter_all_edges(include_exact_bounds=True, include_texts=True))
    assert len(every) == len(results.edges) and all(list(e) == edge_fields + exact_fields + text_fields for e in every)
    assert list(results.iter_all_edges(batch_size=2, include_exact_bounds=True, include_texts=True)) == every
    for e in every:
        assert e["doc1_exact_start"] <= e["doc1_start"] and e["doc2_exact_end"] >= e["doc2_end"]
        assert e["doc1_passage"] == e["doc2_passage"] == texts[e["doc1"]][e["doc1_exact_start"] : e["doc1_exact_end"]]
    # The twins' edge spans the whole document once settled.
    twins = [e for e in every if {e["doc1"], e["doc2"]} == {"orig", "twin"}]
    assert len(twins) == 1 and twins[0]["doc1_passage"] == texts["orig"]

    # Clusters: the members, with the exact bounds, the texts and the passages.
    full_options = dict(include_exact_bounds=True, include_texts=True)
    settled = as_dicts(results.iter_clusters(), **full_options)
    assert as_dicts(results.iter_clusters(batch_size=1), **full_options) == settled
    base = as_dicts(results.iter_clusters())
    assert len(settled) == len(base) > 0
    for c, b in zip(settled, base):
        assert {k: v for k, v in c.items() if k != "docs"} == {k: v for k, v in b.items() if k != "docs"}
        for d, q in zip(c["docs"], b["docs"]):
            assert {k: d[k] for k in q} == q and set(d) == set(q) | {"exact_start", "exact_end", "text", "passage"}
            assert d["text"] == texts[d["id"]] and d["exact_start"] <= d["start"] < d["end"] <= d["exact_end"]
            assert d["passage"] == d["text"][d["exact_start"] : d["exact_end"]]
            assert d["passage"] in c["docs"][0]["passage"]  # the representative's span covers every member's
    for c in results.iter_clusters():
        for m in c.get_members(include_texts=True):
            assert m.exact_start is None and m.passage == m.text[m.start : m.end] == texts[m.name][m.start : m.end]
            assert set(m.to_dict()) == {"id", "start", "end", "score", "text", "passage"}
        for m in c.get_members(include_exact_bounds=True):
            assert m.text is None and m.exact_start <= m.start < m.end <= m.exact_end
            assert set(m.to_dict()) == {"id", "start", "end", "score", "exact_start", "exact_end"}
    assert as_dicts(results.get_clusters("quote-a"), **full_options) == [
        c for c in settled if any(d["id"] == "quote-a" for d in c["docs"])
    ]
    path = str(tmp_path / "clusters.jsonl")
    assert results.write_clusters(path, include_exact_bounds=True, include_texts=True) == len(settled)
    with open(path, "rb") as f:
        assert [json.loads(line) for line in f] == json.loads(json.dumps(settled))


def test_members_of_a_batch_are_read_once(results, monkeypatch):
    """The clusters of a batch share one grouped read of the corpus, whichever of
    them ask for texts, exact bounds or URLs, and none when no one asks."""
    calls = []
    read = results._texts_and_urls

    def counting(doc_ids):
        calls.append(len(doc_ids))
        return read(doc_ids)

    monkeypatch.setattr(results, "_texts_and_urls", counting)
    monkeypatch.setattr(results, "_urls", None)  # the URLs come with the texts
    for _ in results.iter_clusters():
        pass
    assert calls == []
    for c in results.iter_clusters(batch_size=10**6):  # a single batch
        c.get_members(include_texts=True)
        c.get_members(include_exact_bounds=True)
        record = c.to_dict(include_exact_bounds=True, include_texts=True, include_url=True)
        assert all(d["url"] is None for d in record["docs"])  # this corpus has no URLs
    assert len(calls) == 1
    calls.clear()
    n_batches = len(list(results._doc1_batches(1)))
    for c in results.iter_clusters(batch_size=1):
        c.get_members(include_exact_bounds=True, include_texts=True)
    assert len(calls) == n_batches


def reference_cluster_bounds(edges):
    """The cluster bounds by a plain loop (the former implementation)."""
    doc1, starts, ends = edges["doc1"].tolist(), edges["doc1_start"].tolist(), edges["doc1_end"].tolist()
    bounds, a, end = [], 0, -1
    for k in range(len(doc1)):
        if k > a and (doc1[k] != doc1[k - 1] or starts[k] >= end):
            bounds.append((a, k))
            a, end = k, -1
        end = max(end, ends[k])
    if doc1:
        bounds.append((a, len(doc1)))
    return bounds


def test_features_of_the_members(index_dir, tmp_path, monkeypatch):  # noqa: F811
    out = str(tmp_path / "edges")
    run_clustering(index_dir, out, PARAMS, n_workers=1)
    with ClusteringResults.read_from_dir(out) as results:
        with pytest.raises(FileNotFoundError, match="no document features"):
            results.get_doc_feats(["orig"])
        results.add_feats(pub_date=False, n_workers=1)
        assert [f["id"] for f in results.get_doc_feats(["twin", "orig"])] == ["twin", "orig"]
        with pytest.raises(KeyError):
            results.get_doc_feats(["solo-1"])  # in no cluster
        assert results.doc_feats.doc_ids.tolist() == np.flatnonzero(results.clusters_per_doc()).tolist()

        # The features of the members of a cluster, read once per batch.
        calls = []
        read = results.doc_feats.get
        monkeypatch.setattr(results.doc_feats, "get", lambda doc_ids: calls.append(1) or read(doc_ids))
        for cluster in results.iter_clusters():
            assert all(m.feats is None for m in cluster.get_members())
            for m in cluster.get_members(include_texts=True, include_feats=True):
                assert m.feats["id"] == m.name and m.feats["n_chars"] == len(m.text)
                assert m.to_dict()["feats"] == m.feats
        assert len(calls) == 1

        path = str(tmp_path / "clusters.jsonl")
        assert results.write_clusters(path, include_feats=True) == len(list(results.iter_clusters()))
        with open(path, "rb") as f:
            assert all(d["feats"]["id"] == d["id"] for line in f for d in json.loads(line)["docs"])


def test_cluster_bounds_match_the_reference():
    rng = np.random.default_rng(0)
    for n in (0, 1, 2, 10, 1000):
        edges = np.zeros(n, dtype=EDGE_DTYPE)
        edges["doc1"] = rng.integers(0, max(n // 5, 1), n)
        edges["doc2"] = rng.integers(0, 10**6, n)
        edges["doc1_start"] = rng.integers(0, 5000, n)
        edges["doc1_end"] = edges["doc1_start"] + rng.integers(1, 800, n)
        edges = edges[np.lexsort((edges["doc2"], edges["doc1_start"], edges["doc1"]))]
        starts, ends = clusters._cluster_bounds(edges)
        assert list(zip(starts.tolist(), ends.tolist())) == reference_cluster_bounds(edges)
    # Large ids and positions (the key packs doc1 above 32 bits of doc1_end).
    edges = np.zeros(3, dtype=EDGE_DTYPE)
    edges["doc1"] = [2**31, 2**31, 2**31 + 1]
    edges["doc1_start"] = [10, 2**32 - 10, 0]
    edges["doc1_end"] = [2**32 - 5, 2**32 - 1, 5]
    starts, ends = clusters._cluster_bounds(edges)
    assert list(zip(starts.tolist(), ends.tolist())) == reference_cluster_bounds(edges) == [(0, 2), (2, 3)]


def reference_statistics(edges, n_docs):
    """The statistics of edges sorted by ``(doc1, doc1_start, doc2)``, the slow and
    obvious way: ``(cluster table rows, clusters per document, reused characters per
    document)``."""
    table, memberships, chars = [], [set() for _ in range(n_docs)], [set() for _ in range(n_docs)]
    for a, b in reference_cluster_bounds(edges):
        rep, docs = int(edges["doc1"][a]), {int(d) for d in edges["doc2"][a:b]}
        table.append((rep, int(edges["doc1_start"][a]), int(edges["doc1_end"][a:b].max()), b - a, len(docs) + 1, float(edges["score"][a:b].max())))
        for d in docs | {rep}:
            memberships[d].add(a)
    for e in edges:
        for side in ("doc1", "doc2"):
            chars[int(e[side])].update(range(int(e[f"{side}_start"]), int(e[f"{side}_end"])))
    return table, [len(m) for m in memberships], [len(c) for c in chars]


def test_statistics_of_the_run(results):
    table, per_doc, reused = reference_statistics(results.edges, len(SMALL_DOCS))
    assert results.cluster_table().dtype == clusters.CLUSTER_DTYPE and results.cluster_table().tolist() == table
    assert results.clusters_per_doc().tolist() == per_doc and results.reused_chars().tolist() == reused
    # They agree with the cluster objects, and with what is known of the corpus.
    for row, c in zip(results.cluster_table(), results.iter_clusters()):
        assert c.id == f"c{row['representative']}_{row['start']}" and c.end == row["end"] and c.score == row["score"]
        assert row["n_edges"] == len(c.edges) and row["n_docs"] == len(set(c.member_names))
    lengths = results.index.text_lengths()
    for name, tokens in SMALL_DOCS:
        d = results.index.doc_id(name)
        assert results.clusters_per_doc()[d] == len(results.get_clusters(name)) and lengths[d] == len(" ".join(tokens))
        assert (reused[d] == 0) == (name in UNRELATED) and reused[d] <= lengths[d]


def test_statistics_match_the_reference_on_random_edges(results, tmp_path, monkeypatch):
    """Overlapping passages, documents found several times in a cluster, ranges
    without edges, batches and blocks of any size."""
    rng = np.random.default_rng(1)
    n_docs, n, range_size = len(SMALL_DOCS), 200, PARAMS.range_size
    edges = np.zeros(n, dtype=EDGE_DTYPE)
    doc2 = rng.choice([1, 2, 6, 7, 8, 9], size=n)  # no edge in the range [3, 6)
    edges["doc1"], edges["doc2"] = rng.integers(0, doc2), doc2
    for side in ("doc1", "doc2"):
        edges[f"{side}_start"] = rng.integers(0, 3000, n)
        edges[f"{side}_end"] = edges[f"{side}_start"] + rng.integers(1, 150, n)
    edges["score"] = rng.integers(1, 50, n)
    edges = edges[np.lexsort((edges["doc1"], edges["doc2_start"], edges["doc2"]))]

    out = tmp_path / "edges"
    out.mkdir()
    shutil.copy(os.path.join(results.out_dir, clustering.PARAMS_FILE), out)
    with open(out / "edges-0000.bin", "wb") as f, open(out / "done-0000.jsonl", "w", encoding="utf-8") as done:
        for r in (0, 2, 3):  # the range 1 is missing: a partial run
            records = edges[edges["doc2"] // range_size == r]
            done.write(json.dumps({"range": r, "offset": f.tell(), "n_edges": len(records)}) + "\n")
            f.write(records.tobytes())

    def run_here(n_workers, fn, tasks, unit, on_result=None):  # index_builder._run_pool without the processes
        done = [fn(task) for task in tasks]
        for k, result in enumerate(done if on_result else []):
            on_result(k, result)
        return done

    monkeypatch.setattr(index_builder, "_run_pool", run_here)
    expected = None
    for block_size in (1, 2, 4, 1024):  # of the coarse index of the sorted edges: smaller and larger than the ranges
        clustering.sort_edges(str(out), n_workers=1, block_size=block_size)
        with ClusteringResults.read_from_dir(str(out)) as random_results:
            expected = expected or reference_statistics(random_results.edges, n_docs)
            for batch in (1, 7, 10**6):
                monkeypatch.setattr(clusters, "STATS_BATCH", batch)
                assert random_results.cluster_table().tolist() == expected[0]
                assert random_results.clusters_per_doc().tolist() == expected[1]
            assert random_results.reused_chars().tolist() == expected[2]
    table, per_doc, _ = expected
    assert any(row[4] < row[3] + 1 for row in table)  # some document is several times in a cluster
    assert sum(per_doc) == sum(row[4] for row in table)


def test_sample_clusters(results, monkeypatch):
    every = list(results.iter_clusters())
    with pytest.raises(ValueError):
        results.sample_clusters(0)
    assert results.sample_clusters(len(every)) == results.sample_clusters(10**6) == every
    seen = set()
    for seed in range(20):
        sample = results.sample_clusters(2, seed=seed)
        assert len(sample) == 2 and sample == [c for c in every if c in sample]  # distinct, in the order of the run
        assert sample == results.sample_clusters(2, seed=seed)
        seen |= {c.id for c in sample}
    assert seen == {c.id for c in every}
    # The members are those of the run, their texts read once for the whole sample.
    calls = []
    read = results._texts
    monkeypatch.setattr(results, "_texts", lambda doc_ids: calls.append(1) or read(doc_ids))
    options = dict(include_exact_bounds=True, include_texts=True)
    sample = results.sample_clusters(2)
    dicts = as_dicts(sample, **options)
    assert len(calls) == 1
    assert dicts == [c.to_dict(**options) for c in every if c in sample]


def test_results_sort_the_edges_when_missing_or_out_of_date(index_dir, tmp_path):  # noqa: F811
    out = str(tmp_path / "edges")
    run_clustering(index_dir, out, PARAMS, n_workers=1)
    with ClusteringResults.read_from_dir(out) as results:
        before = as_dicts(results.iter_clusters())
    # Missing: written on first use.
    for name in (clustering.SORTED_FILE, clustering.SORTED_BOUNDS_FILE, clustering.SORTED_META_FILE):
        os.remove(os.path.join(out, name))
    assert not clustering.sorted_up_to_date(out)
    with ClusteringResults.read_from_dir(out) as results:
        assert as_dicts(results.iter_clusters()) == before
    assert clustering.sorted_up_to_date(out)
    # Out of date: a range dropped from a manifest (the copy is made from the ranges listed).
    done_path = os.path.join(out, "done-0000.jsonl")
    with open(done_path, "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f]
    dropped = next(line["range"] for line in lines if line["n_edges"])
    kept = [line for line in lines if line["range"] != dropped]
    with open(done_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(line) + "\n" for line in kept)
    assert not clustering.sorted_up_to_date(out)
    with ClusteringResults.read_from_dir(out) as results:
        assert len(results.edges) == len(read_edges(out)) == sum(line["n_edges"] for line in kept)
        assert sorted(map(tuple, results.edges.tolist())) == sorted(map(tuple, read_edges(out).tolist()))
        assert sum(c.size - 1 for c in results.iter_clusters()) == len(results.edges)
    assert clustering.sorted_up_to_date(out)


def test_results_of_a_run_without_edges(index_dir, tmp_path):  # noqa: F811
    out = str(tmp_path / "edges")
    params = ClusteringParams(**{**PARAMS.to_dict(), "min_fragment_length": 1e9})  # no passage is that long
    run_clustering(index_dir, out, params, n_workers=1)
    assert len(read_edges(out)) == 0 and clustering.sorted_up_to_date(out)
    with ClusteringResults.read_from_dir(out) as results:
        assert len(results.edges) == 0 and results.edges.dtype == EDGE_DTYPE
        assert list(results.iter_all_edges()) == [] and list(results.iter_clusters()) == []
        name = SMALL_DOCS[0][0]
        assert results.get_edges(name) == [] and results.get_clusters(name) == []
        with pytest.raises(KeyError):
            results.get_cluster(f"c{results.index.doc_id(name)}_0")
        assert len(results.cluster_table()) == 0 and results.sample_clusters(5) == []
        for per_doc in (results.clusters_per_doc(), results.reused_chars()):
            assert per_doc.tolist() == [0] * len(SMALL_DOCS)
        assert results.write_clusters(str(tmp_path / "clusters.jsonl")) == 0
