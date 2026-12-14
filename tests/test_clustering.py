"""Tests of deja_lu.clustering on the small synthetic corpus of ``test_retrieval``
(known reuse relations): the edges found, their spans, the seed extractors, and
the distribution / restart machinery of ``run_clustering``.
"""

import itertools
import json
import os

import numpy as np
import pytest
from test_retrieval import CHARS_PER_TOKEN, LENGTH, PASSAGE_OFFSETS, SMALL_DOCS, UNRELATED, WINDOW, exact_token_span, write_corpus

from deja_lu import clustering
from deja_lu.clustering import (
    EDGE_DTYPE,
    AllFingerprints,
    ClusteringParams,
    ClusteringResults,
    CountVotes,
    RarityVotes,
    WindowMinDf,
    candidate_votes,
    cluster_docs,
    cluster_range,
    completed_ranges,
    read_edges,
    read_run,
    run_clustering,
)
from deja_lu.index_builder import build_index
from deja_lu.indexes import ForwardIndex

K = 3  # heads: the five passage copies see only the three smallest ids
SHORT = 120.0  # chain threshold below 2 fingerprints: every shared region of the corpus is a chain
# Small ranges and batches, so that the corpus of ten documents spans several of
# each; a small window, so that the ~10 fingerprints of the passage yield several
# seeds (a passage needs at least min_votes seeds to be found).
PARAMS = ClusteringParams(min_fragment_length=SHORT, omega=3, range_size=3, batch_size=2)


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("small")
    corpus = write_corpus(root / "corpus.jsonl", SMALL_DOCS)
    build_index(corpus, str(root / "index"), LENGTH, WINDOW, n_workers=1, nb_heads=K).close()
    return str(root / "index")


@pytest.fixture(scope="module")
def index(index_dir):
    with ForwardIndex(index_dir) as idx:
        yield idx


def groups(index):
    """The sets of documents sharing text, as sorted doc ids."""
    ids = {name: index.doc_id(name) for name, _ in SMALL_DOCS}
    return [
        sorted(ids[n] for n in PASSAGE_OFFSETS),
        sorted([ids["orig"], ids["twin"]]),
        sorted([ids["pair-a"], ids["pair-b"]]),
    ]


def expected_pairs(index):
    """The (doc, other) pairs, other < doc, of the edges: for every document of a
    group, the smallest id of the group below it (its hub), which the heads of a
    fingerprint shared by the whole group always point at.  Links to other members
    are not emitted: once the hub is found, the seeds of the passage stop voting.
    (The twin of smaller id is the hub of the whole document; if a quote has a
    smaller id than the other twin, that twin also links its passage to the quote.)"""
    pairs = set()
    for group in groups(index):
        for i, d in enumerate(group):
            if i:
                pairs.add((d, group[0]))
    return pairs


def possible_pairs(index):
    """(doc, other) pairs within a group: the only legitimate edges."""
    return {(d, e) for group in groups(index) for d, e in itertools.combinations(group[::-1], 2)}


def check_edges(index, edges):
    names = dict(SMALL_DOCS)
    assert edges.dtype == EDGE_DTYPE
    assert np.all(edges["doc1"] < edges["doc2"])
    pairs = {(int(e["doc2"]), int(e["doc1"])) for e in edges}
    assert len(pairs) == len(edges), "one edge per pair on this corpus"
    assert pairs == expected_pairs(index)
    for e in edges:
        a, b = index.doc_name(int(e["doc2"])), index.doc_name(int(e["doc1"]))  # the later document, its representative
        assert a not in UNRELATED and b not in UNRELATED
        (s1, e1), (s2, e2) = (e["doc2_start"], e["doc2_end"]), (e["doc1_start"], e["doc1_end"])
        assert s1 < e1 and s2 < e2 and e["score"] > 0
        c_ = CHARS_PER_TOKEN
        if {a, b} == {"orig", "twin"}:
            assert s1 == s2 < WINDOW * c_ and e1 == e2 > (len(names["orig"]) - LENGTH - WINDOW) * c_
        elif a in PASSAGE_OFFSETS and b in PASSAGE_OFFSETS:
            assert PASSAGE_OFFSETS[a] * c_ <= s1 and e1 <= (PASSAGE_OFFSETS[a] + 40) * c_
            assert PASSAGE_OFFSETS[b] * c_ <= s2 and e2 <= (PASSAGE_OFFSETS[b] + 40) * c_
        else:  # pair-b copies pair-a[100:130] at offset 50
            span_b, span_a = ((s1, e1), (s2, e2)) if a == "pair-b" else ((s2, e2), (s1, e1))
            assert 50 * c_ <= span_b[0] and span_b[1] <= 80 * c_
            assert 100 * c_ <= span_a[0] and span_a[1] <= 130 * c_


def test_cluster_range_finds_the_reuse_relations(index):
    comparator = PARAMS.comparator(index)
    edges = cluster_range(index, comparator, 0, index.num_documents, PARAMS)
    check_edges(index, edges)
    assert edges["doc2"].tolist() == sorted(edges["doc2"].tolist())
    # The union of ranges is the whole.
    parts = [cluster_range(index, comparator, lo, min(lo + 3, index.num_documents), PARAMS) for lo in range(0, index.num_documents, 3)]
    assert np.concatenate(parts).tolist() == edges.tolist()
    assert len(cluster_range(index, comparator, 0, 0, PARAMS)) == 0
    # Batching is an implementation detail: the edges do not depend on it.
    for batch_size in (1, 10):
        params = ClusteringParams(**{**PARAMS.to_dict(), "batch_size": batch_size})
        assert cluster_range(index, comparator, 0, index.num_documents, params).tolist() == edges.tolist()
    # cluster_docs takes any set of ids, in any order, and yields their edges.
    ids = np.arange(index.num_documents)
    assert cluster_docs(index, comparator, ids[::-1], PARAMS).tolist() == edges.tolist()
    some = ids[1::2]
    subset = cluster_docs(index, comparator, some, PARAMS)
    assert subset.tolist() == edges[np.isin(edges["doc2"], some)].tolist()
    assert len(cluster_docs(index, comparator, np.empty(0, dtype=np.int64), PARAMS)) == 0


def test_candidate_votes_list_the_qualifying_candidates(index):
    ids = np.arange(index.num_documents)
    votes = candidate_votes(index, ids, PARAMS)
    assert votes.dtype == clustering.VOTES_DTYPE
    assert np.all(votes["candidate"] < votes["doc"])
    assert len({(int(v["doc"]), int(v["candidate"])) for v in votes}) == len(votes)
    qualified = {(int(v["doc"]), int(v["candidate"])) for v in votes if v["votes"] >= PARAMS.min_votes}
    # Every pair linked by an edge was a qualifying candidate, and the unrelated
    # documents qualify for nothing.
    edges = cluster_range(index, PARAMS.comparator(index), 0, index.num_documents, PARAMS)
    assert {(int(e["doc2"]), int(e["doc1"])) for e in edges} <= qualified
    # Restricting the documents restricts the pairs.
    some = ids[::2]
    assert candidate_votes(index, some, PARAMS).tolist() == votes[np.isin(votes["doc"], some)].tolist()


def test_seed_extractors(index):
    assert index.min_df == 2
    df = np.asarray(index.df)
    assert df.min() >= 2
    rare = ClusteringParams(**{**PARAMS.to_dict(), "max_df": 2})  # the orig/twin and pair fingerprints only
    for params in (PARAMS, rare):
        window, every = WindowMinDf(params), AllFingerprints(params)
        for d in range(index.num_documents):
            fp = index.forward(d)["fp"]
            eligible = np.flatnonzero(df[fp] <= params.max_df)
            assert every.select(fp, df[fp]).tolist() == eligible.tolist()
            seeds = window.select(fp, df[fp])
            assert set(seeds.tolist()) <= set(eligible.tolist())
            assert np.all(np.diff(seeds) > 0), "seeds are indices in position order"
            # One seed per window of omega eligible fingerprints at most, at least one if any.
            assert len(seeds) <= max(len(eligible) - params.omega + 1, 1)
            assert (len(seeds) > 0) == (len(eligible) > 0)
    # Deterministic toy case: minima (ties by smallest id) of windows of 3 over the
    # eligible fingerprints [5, 9, 1, 7, 3] (fp 8 is boilerplate), as indices.
    fp_ids = np.array([5, 9, 1, 7, 3, 8], dtype=np.uint64)
    dfs = np.array([4, 2, 3, 9, 2, 10_001], dtype=np.uint32)
    assert WindowMinDf(ClusteringParams(omega=3)).select(fp_ids, dfs).tolist() == [1, 4]
    assert WindowMinDf(ClusteringParams(omega=2)).select(fp_ids, dfs).tolist() == [1, 2, 4]
    assert WindowMinDf(ClusteringParams(omega=10)).select(fp_ids, dfs).tolist() == [4]
    assert AllFingerprints(ClusteringParams()).select(fp_ids, dfs).tolist() == [0, 1, 2, 3, 4]
    assert WindowMinDf(ClusteringParams(omega=3)).select(fp_ids[:0], dfs[:0]).tolist() == []
    # The boilerplate entry is skipped, not counted: indices refer to the full arrays.
    fp_ids = np.array([5, 8, 9, 1, 7, 3], dtype=np.uint64)
    dfs = np.array([4, 10_001, 2, 3, 9, 2], dtype=np.uint32)
    assert WindowMinDf(ClusteringParams(omega=3)).select(fp_ids, dfs).tolist() == [2, 5]


def test_partial_index_is_refused(tmp_path):
    corpus = write_corpus(tmp_path / "corpus.jsonl", SMALL_DOCS[:4])
    with build_index(corpus, str(tmp_path / "index"), LENGTH, WINDOW, n_workers=1, nb_heads=K, compact_index=False) as partial:
        with pytest.raises(ValueError, match="min_df >= 2"):
            cluster_range(partial, PARAMS.comparator(partial), 0, 1, PARAMS)


def test_all_fingerprints_seeds_find_at_least_the_window_edges(index):
    comparator = PARAMS.comparator(index)
    params = ClusteringParams(**{**PARAMS.to_dict(), "seeds": "all"})
    window = cluster_range(index, comparator, 0, index.num_documents, PARAMS)
    every = cluster_range(index, comparator, 0, index.num_documents, params)
    check_edges(index, every)
    assert set(map(tuple, window.tolist())) <= set(map(tuple, every.tolist()))


def test_vote_weightings():
    params = ClusteringParams(max_df=200)
    df = np.array([2, 20, 200], dtype=np.uint32)
    assert CountVotes(params)(df).tolist() == [1.0, 1.0, 1.0]
    weights = RarityVotes(params)(df)
    assert weights.tolist() == pytest.approx([1.0, 0.5, 0.0])  # log(100)/log(100), log(10)/log(100), 0
    assert np.all(np.diff(RarityVotes(params)(np.arange(2, 201))) < 0)
    with pytest.raises(ValueError, match="max_df"):
        ClusteringParams(votes="rarity", max_df=2)
    with pytest.raises(ValueError):
        ClusteringParams(votes="idf")


def test_local_scores():
    # Votes of a pair add up only within `span` characters of each other.
    group = np.array([0, 0, 0, 1, 1, 3, 3], dtype=np.int64)
    position = np.array([0, 500, 5000, 10, 20, 0, 1001], dtype=np.int64)
    weight = np.array([1.0, 1.0, 1.0, 0.5, 0.25, 1.0, 1.0])
    assert clustering._local_scores(group, position, weight, 1000.0, 4).tolist() == [2.0, 0.75, 0.0, 1.0]
    assert clustering._local_scores(group, position, weight, 1001.0, 4).tolist() == [2.0, 0.75, 0.0, 2.0]
    assert clustering._local_scores(group, position, weight, 10_000.0, 4).tolist() == [3.0, 0.75, 0.0, 2.0]
    assert clustering._local_scores(group[:0], position[:0], weight[:0], 1000.0, 2).tolist() == [0.0, 0.0]


def test_votes_add_up_only_within_min_fragment_length(index):
    comparator = PARAMS.comparator(index)
    n = index.num_documents
    # Seeds lie at least a token apart: within one character, no candidate ever
    # reaches two votes, although the comparator would accept any chain.
    tight = ClusteringParams(**{**PARAMS.to_dict(), "min_fragment_length": 1.0})
    assert len(cluster_range(index, comparator, 0, n, tight)) == 0
    assert all(len(comparator.chains_of_entries(index.forward(d), index.forward(e), 1.0)) for d, e in expected_pairs(index))


def test_one_edge_per_region(index):
    edges = cluster_range(index, PARAMS.comparator(index), 0, index.num_documents, PARAMS)
    ids = {name: index.doc_id(name) for name, _ in SMALL_DOCS}
    copies = sorted(ids[n] for n in PASSAGE_OFFSETS)
    hub = copies[0]
    # Every later copy of the passage links it to the hub and to no other copy...
    for d in copies[1:]:
        assert {int(e["doc1"]) for e in edges[edges["doc2"] == d]} & set(copies) == {hub}
    # ...and the twins share their whole text, a region that contains the passage:
    # the later twin has one edge for the whole document, plus one for the passage
    # if a quote (of smaller id) is the hub of the passage rather than the twins.
    first, second = sorted([ids["orig"], ids["twin"]])
    twin_edges = edges[edges["doc2"] == second]
    assert twin_edges["doc1"].tolist() == sorted({first, hub} if hub < second else {first})
    whole = twin_edges[twin_edges["doc1"] == first]
    assert len(whole) == 1 and whole["doc2_start"][0] < WINDOW * CHARS_PER_TOKEN
    if hub != first:
        quote = twin_edges[twin_edges["doc1"] == hub]
        assert len(quote) == 1 and quote["doc2_start"][0] >= PASSAGE_OFFSETS["orig"] * CHARS_PER_TOKEN
    # Comparisons stop at max_targets: with a single one, the later twin finds its
    # smallest candidate only.
    one = ClusteringParams(**{**PARAMS.to_dict(), "max_targets": 1})
    capped = cluster_range(index, PARAMS.comparator(index), 0, index.num_documents, one)
    assert capped[capped["doc2"] == second]["doc1"].tolist() == [min(first, hub)]


def test_rarity_weighted_votes_let_a_single_rare_seed_suffice(index):
    comparator = PARAMS.comparator(index)
    n = index.num_documents
    # One seed per document, its rarest fingerprint: no candidate ever gets two votes...
    one_seed = {**PARAMS.to_dict(), "omega": 1000}
    assert len(cluster_range(index, comparator, 0, n, ClusteringParams(**one_seed))) == 0
    # ...but a seed found in two documents only (weight 1) is enough on its own: the
    # twins and the pair, whose rarest fingerprints have df 2, are found.  (The five
    # copies of the passage have df 5 inside it, weight below 1; whether some quotes
    # share a rarer fingerprint of a boundary window depends on the winnowing.)
    rarity = ClusteringParams(**{**one_seed, "votes": "rarity", "min_votes": 1.0})
    edges = cluster_range(index, comparator, 0, n, rarity)
    assert np.all(edges["doc1"] < edges["doc2"])
    assert {(int(e["doc2"]), int(e["doc1"])) for e in edges} <= possible_pairs(index)
    found = {frozenset((index.doc_name(int(e["doc1"])), index.doc_name(int(e["doc2"])))) for e in edges}
    assert {frozenset({"orig", "twin"}), frozenset({"pair-a", "pair-b"})} <= found
    # With the usual seeds, rarity weighting finds at least the counted edges on this
    # corpus (every eligible fingerprint has df <= 5, so two votes weigh over 1).
    params = ClusteringParams(**{**PARAMS.to_dict(), "votes": "rarity", "min_votes": 1.0})
    counted = cluster_range(index, comparator, 0, n, PARAMS)
    weighted = cluster_range(index, comparator, 0, n, params)
    check_edges(index, weighted)
    assert set(map(tuple, counted.tolist())) <= set(map(tuple, weighted.tolist()))


def test_params_validation_and_round_trip():
    assert ClusteringParams.from_dict(PARAMS.to_dict()) == PARAMS
    assert PARAMS.to_dict()["edit_rate"] == PARAMS.edit_rate == 0.2
    with pytest.raises(ValueError):
        ClusteringParams(seeds="random")
    with pytest.raises(ValueError):
        ClusteringParams(min_votes=0)
    assert ClusteringParams(min_votes=0.5).min_votes == 0.5
    with pytest.raises(ValueError):
        ClusteringParams(head_length=0)
    with pytest.raises(ValueError):
        ClusteringParams(edit_rate=1.0)


def test_edit_rate_reaches_the_comparator(index):
    strict = ClusteringParams(**{**PARAMS.to_dict(), "edit_rate": 0.0})
    assert strict.comparator(index).edit_rate == 0.0
    assert strict.comparator(index).min_score(SHORT) > PARAMS.comparator(index).min_score(SHORT)


def test_head_length_cannot_exceed_the_index(index):
    params = ClusteringParams(**{**PARAMS.to_dict(), "head_length": K + 1})
    with pytest.raises(ValueError):
        cluster_range(index, params.comparator(index), 0, 1, params)


def test_run_clustering_single_job_and_restart(index_dir, index, tmp_path):
    out = str(tmp_path / "edges")
    run_clustering(index_dir, out, PARAMS, n_workers=2)
    n_ranges = -(-index.num_documents // PARAMS.range_size)
    assert completed_ranges(out) == set(range(n_ranges))
    assert sorted(os.listdir(out)) == ["done-0000.jsonl", "edges-0000.bin", "params.json"]
    edges = read_edges(out)
    check_edges(index, edges)
    assert clustering.read_params(out) == PARAMS
    assert read_run(out) == (os.path.abspath(index_dir), PARAMS)
    ranges = [r for r, _ in clustering.iter_edges(out)]
    assert sorted(ranges) == list(range(n_ranges))

    # A second run finds nothing to do and changes nothing.
    before = {name: os.path.getsize(os.path.join(out, name)) for name in os.listdir(out)}
    run_clustering(index_dir, out, PARAMS, n_workers=1)
    assert {name: os.path.getsize(os.path.join(out, name)) for name in os.listdir(out)} == before
    assert read_edges(out).tolist() == edges.tolist()

    # Different parameters, or another index, are refused unless the directory is emptied.
    other = ClusteringParams(**{**PARAMS.to_dict(), "min_votes": 1})
    with pytest.raises(ValueError, match="different parameters"):
        run_clustering(index_dir, out, other, n_workers=1)
    with pytest.raises(ValueError, match="another index"):
        run_clustering(str(tmp_path / "elsewhere"), out, PARAMS, n_workers=1)
    run_clustering(index_dir, out, other, n_workers=1, delete_existing=True)
    assert clustering.read_params(out) == other
    check_edges(index, read_edges(out))
    # The params.json of an older run is refused with a clear message: one without
    # the edge format (36-byte records with loose ends), or with parameters only.
    with open(os.path.join(out, "params.json"), "r", encoding="utf-8") as f:
        recorded = json.load(f)
    assert recorded["edge_format"] == clustering.EDGE_FORMAT
    with open(os.path.join(out, "params.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in recorded.items() if k != "edge_format"}, f)
    with pytest.raises(ValueError, match="older run.*rerun"):
        read_run(out)
    with open(os.path.join(out, "params.json"), "w", encoding="utf-8") as f:
        json.dump(other.to_dict(), f)
    with pytest.raises(ValueError, match="older run"):
        read_run(out)


@pytest.fixture(scope="module")
def results(index_dir, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("results") / "edges")
    run_clustering(index_dir, out, PARAMS, n_workers=1)
    with ClusteringResults.read_from_dir(out) as results:
        yield results


def test_results_read_the_run_and_its_index(results, index_dir, tmp_path):
    assert results.params == PARAMS and os.path.samefile(results.index_dir, index_dir)
    assert results.index.num_documents == len(SMALL_DOCS)
    assert results.edges.dtype == EDGE_DTYPE and len(results.edges) == len(read_edges(results.out_dir))
    # The index can be given explicitly (e.g. after a move); a missing one is reported.
    with ClusteringResults.read_from_dir(results.out_dir, index_dir=index_dir) as same:
        assert same.edges.tolist() == results.edges.tolist()
    with pytest.raises(ValueError, match="pass index_dir"):
        ClusteringResults.read_from_dir(results.out_dir, index_dir=str(tmp_path / "nowhere"))
    text = results.describe()
    assert f"{len(results.edges)} edges" in text and "largest stars" in text and "score quantiles" in text


def test_results_edges_of_a_document(results):
    pd = pytest.importorskip("pandas")
    ids = {name: results.index.doc_id(name) for name, _ in SMALL_DOCS}
    hub = min(PASSAGE_OFFSETS, key=ids.get)
    for name in PASSAGE_OFFSETS:
        frame = results.get_edges(name)
        assert isinstance(frame, pd.DataFrame) and list(frame.columns) == list(clustering.EDGE_FIELDS)
        assert ((frame["doc1"] == name) | (frame["doc2"] == name)).all()
        assert (frame["doc1_start"] < frame["doc1_end"]).all() and (frame["doc2_start"] < frame["doc2_end"]).all()
        assert (frame["score"] > 0).all()
        expected = {(int(e["doc2"]), int(e["doc1"])) for e in results.edges if ids[name] in (int(e["doc1"]), int(e["doc2"]))}
        assert {(ids[a], ids[b]) for a, b in zip(frame["doc2"], frame["doc1"])} == expected
        assert len(frame) == len(expected)
        if name != hub:  # every copy is linked to the hub of the passage
            assert hub in set(frame["doc1"])
    # The hub is doc1 of every edge of the passage; an unrelated document has none.
    assert (results.get_edges(hub)["doc1"] == hub).all() or hub in {"orig", "twin"}
    for name in UNRELATED:
        assert len(results.get_edges(name)) == 0
    with pytest.raises(KeyError):
        results.get_edges("no-such-document")
    # The whole set, in one frame or in batches.
    whole = results.get_all_edges()
    assert len(whole) == len(results.edges) and list(whole.columns) == list(clustering.EDGE_FIELDS)
    batches = list(results.iter_all_edges(batch_size=2))
    assert [len(b) for b in batches] == [2] * (len(whole) // 2) + ([len(whole) % 2] if len(whole) % 2 else [])
    assert pd.concat(batches, ignore_index=True).equals(whole)
    assert whole["doc1"].tolist() == results.index.doc_names(results.edges["doc1"])


def test_results_clusters_group_the_edges_by_passage(results, tmp_path):
    ids = {name: results.index.doc_id(name) for name, _ in SMALL_DOCS}
    clusters = results.get_clusters()
    assert clusters == list(results.iter_clusters())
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
        assert own and all(any(d["id"] == name for d in c["docs"]) for c in own)
        assert own == [c for c in clusters if any(d["id"] == name for d in c["docs"])]
    assert results.get_clusters("solo-1") == []
    # Written as JSONL, the clusters are what the feature extractor reads.
    path = str(tmp_path / "clusters.jsonl")
    assert results.write_clusters(path) == len(clusters)
    with open(path, "rb") as f:
        rows = [json.loads(line) for line in f]
    assert rows == json.loads(json.dumps(clusters))
    from deja_lu import feature_extractor

    memberships = feature_extractor.memberships_of(feature_extractor.read_clusters(path))
    assert set(memberships) == {d["id"].encode("utf-8") for c in clusters for d in c["docs"]}
    assert all((start, end) != (-1, -1) for spans in memberships.values() for _, start, end in spans)


def test_results_settle_exact_bounds_and_attach_texts(results, tmp_path):
    pd = pytest.importorskip("pandas")
    docs = dict(SMALL_DOCS)
    texts = {name: " ".join(tokens) for name, tokens in SMALL_DOCS}
    edge_columns, exact_columns, text_columns = (list(f) for f in (clustering.EDGE_FIELDS, clustering.EXACT_FIELDS, clustering.TEXT_FIELDS))
    plain = results.get_edges("quote-a")
    frame = results.get_edges("quote-a", include_exact_bounds=True, include_texts=True)
    assert list(frame.columns) == edge_columns + exact_columns + text_columns and len(frame) == len(plain) > 0
    assert frame[edge_columns].equals(plain)
    for row in frame.itertuples():
        a, b = row.doc1, row.doc2
        assert row.doc1_text == texts[a] and row.doc2_text == texts[b]
        assert row.doc1_exact_start <= row.doc1_start < row.doc1_end <= row.doc1_exact_end
        assert row.doc2_exact_start <= row.doc2_start < row.doc2_end <= row.doc2_exact_end
        # The passages are the same words, cut at the exact bounds...
        assert row.doc1_passage == texts[a][row.doc1_exact_start : row.doc1_exact_end]
        assert row.doc2_passage == texts[b][row.doc2_exact_start : row.doc2_exact_end] == row.doc1_passage
        # ...which are those of the copied passage, extended over any equal neighbour.
        expected = exact_token_span(docs[a], docs[b], PASSAGE_OFFSETS[a], PASSAGE_OFFSETS[b], 40)
        assert (row.doc1_exact_start, row.doc1_exact_end, row.doc2_exact_start, row.doc2_exact_end) == expected
    # Each option on its own; the passage then follows the recorded bounds.
    frame = results.get_edges("quote-a", include_texts=True)
    assert list(frame.columns) == edge_columns + text_columns
    for row in frame.itertuples():
        assert row.doc1_passage == texts[row.doc1][row.doc1_start : row.doc1_end]
        assert row.doc2_passage == texts[row.doc2][row.doc2_start : row.doc2_end]
    frame = results.get_edges("quote-a", include_exact_bounds=True)
    assert list(frame.columns) == edge_columns + exact_columns
    empty = results.get_edges("solo-1", include_exact_bounds=True, include_texts=True)
    assert len(empty) == 0 and list(empty.columns) == edge_columns + exact_columns + text_columns
    # The whole set, in one frame or in batches, settles every edge alike.
    whole = results.get_all_edges(include_exact_bounds=True, include_texts=True)
    assert list(whole.columns) == edge_columns + exact_columns + text_columns and len(whole) == len(results.edges)
    batches = list(results.iter_all_edges(batch_size=2, include_exact_bounds=True, include_texts=True))
    assert pd.concat(batches, ignore_index=True).equals(whole)
    assert (whole["doc1_exact_start"] <= whole["doc1_start"]).all() and (whole["doc2_exact_end"] >= whole["doc2_end"]).all()
    for row in whole.itertuples():
        assert row.doc1_passage == row.doc2_passage == texts[row.doc1][row.doc1_exact_start : row.doc1_exact_end]
    # The twins' edge spans the whole document once settled.
    twins = whole[(whole["doc1"].isin(["orig", "twin"])) & (whole["doc2"].isin(["orig", "twin"]))]
    assert len(twins) == 1 and twins.iloc[0]["doc1_passage"] == texts["orig"]

    # Clusters: the same dictionaries, with the exact bounds, the texts and the passages.
    clusters = results.get_clusters(include_exact_bounds=True, include_texts=True)
    base = results.get_clusters()
    assert len(clusters) == len(base) > 0
    for c, b in zip(clusters, base):
        assert {k: v for k, v in c.items() if k != "docs"} == {k: v for k, v in b.items() if k != "docs"}
        for d, q in zip(c["docs"], b["docs"]):
            assert {k: d[k] for k in q} == q and set(d) == set(q) | {"exact_start", "exact_end", "text", "passage"}
            assert d["text"] == texts[d["id"]] and d["exact_start"] <= d["start"] < d["end"] <= d["exact_end"]
            assert d["passage"] == d["text"][d["exact_start"] : d["exact_end"]]
            assert d["passage"] in c["docs"][0]["passage"]  # the representative's span covers every member's
    only_texts = results.get_clusters(include_texts=True)
    for c in only_texts:
        for d in c["docs"]:
            assert set(d) == {"id", "start", "end", "score", "text", "passage"} and d["passage"] == d["text"][d["start"] : d["end"]]
    assert results.get_clusters("quote-a", include_exact_bounds=True, include_texts=True) == [
        c for c in clusters if any(d["id"] == "quote-a" for d in c["docs"])
    ]
    path = str(tmp_path / "clusters.jsonl")
    assert results.write_clusters(path, include_exact_bounds=True, include_texts=True) == len(clusters)
    with open(path, "rb") as f:
        assert [json.loads(line) for line in f] == json.loads(json.dumps(clusters))


def test_run_clustering_over_several_jobs(index_dir, index, tmp_path):
    out = str(tmp_path / "edges")
    for job in (2, 0, 1):
        run_clustering(index_dir, out, PARAMS, n_workers=1, job=job, n_jobs=3)
        assert os.path.isfile(os.path.join(out, f"done-{job:04d}.jsonl"))
    n_ranges = -(-index.num_documents // PARAMS.range_size)
    assert completed_ranges(out) == set(range(n_ranges))
    edges = read_edges(out)
    check_edges(index, edges)
    # Same edges as a single job, up to order.
    single = str(tmp_path / "single")
    run_clustering(index_dir, single, PARAMS, n_workers=1)
    assert sorted(map(tuple, edges.tolist())) == sorted(map(tuple, read_edges(single).tolist()))
    # Jobs come from the SLURM environment by default.
    env_out = str(tmp_path / "env")
    os.environ.update(SLURM_ARRAY_TASK_ID="1", SLURM_ARRAY_TASK_COUNT="2")
    try:
        run_clustering(index_dir, env_out, PARAMS, n_workers=1)
    finally:
        del os.environ["SLURM_ARRAY_TASK_ID"], os.environ["SLURM_ARRAY_TASK_COUNT"]
    assert completed_ranges(env_out) == set(range(1, n_ranges, 2))
    with pytest.raises(ValueError):
        run_clustering(index_dir, str(tmp_path / "bad"), PARAMS, n_workers=1, job=3, n_jobs=3)


def test_partial_records_of_a_crashed_job_are_ignored(index_dir, index, tmp_path):
    out = str(tmp_path / "edges")
    run_clustering(index_dir, out, PARAMS, n_workers=1)
    edges = read_edges(out)
    # Records appended without a manifest line (a job killed mid-write) are invisible...
    with open(os.path.join(out, "edges-0000.bin"), "ab") as f:
        f.write(np.zeros(3, dtype=EDGE_DTYPE).tobytes())
    assert read_edges(out).tolist() == edges.tolist()
    # ...and a manifest with a missing range makes that range run again.
    done_path = os.path.join(out, "done-0000.jsonl")
    with open(done_path, "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f]
    with open(done_path, "w", encoding="utf-8") as f:
        for line in lines[:-1]:
            f.write(json.dumps(line) + "\n")
    missing = lines[-1]["range"]
    assert missing not in completed_ranges(out)
    run_clustering(index_dir, out, PARAMS, n_workers=1)
    assert completed_ranges(out) == {line["range"] for line in lines}
    assert sorted(map(tuple, read_edges(out).tolist())) == sorted(map(tuple, edges.tolist()))
