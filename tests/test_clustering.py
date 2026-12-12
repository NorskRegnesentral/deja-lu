"""Tests of deja_lu.clustering on the small synthetic corpus of ``test_retrieval``
(known reuse relations): the edges found, their spans, the seed extractors, and
the distribution / restart machinery of ``run_clustering``.
"""

import itertools
import json
import os

import numpy as np
import pytest
from test_retrieval import CHARS_PER_TOKEN, LENGTH, PASSAGE_OFFSETS, SMALL_DOCS, UNRELATED, WINDOW, write_corpus

from deja_lu import clustering
from deja_lu.clustering import (
    EDGE_DTYPE,
    AllFingerprints,
    ClusteringParams,
    CountVotes,
    RarityVotes,
    WindowMinDf,
    candidate_votes,
    cluster_docs,
    cluster_range,
    completed_ranges,
    edges_with_names,
    read_edges,
    run_clustering,
)
from deja_lu.index_builder import build_index
from deja_lu.indexes import ForwardIndex

K = 3  # heads: the five passage copies see only the three smallest ids
SHORT = 120.0  # see test_comparators.SHORT
END_SLACK = round((LENGTH + WINDOW) * 5.5)  # see test_comparators.END_SLACK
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
    assert np.all(edges["other"] < edges["doc"])
    pairs = {(int(e["doc"]), int(e["other"])) for e in edges}
    assert len(pairs) == len(edges), "one edge per pair on this corpus"
    assert pairs == expected_pairs(index)
    for e in edges_with_names(index, edges):
        a, b = e["doc"], e["other"]
        assert a not in UNRELATED and b not in UNRELATED
        (s1, e1), (s2, e2) = e["doc_span"], e["other_span"]
        assert s1 < e1 <= e["doc_loose_end"] and s2 < e2 <= e["other_loose_end"] and e["weight"] > 0
        c_ = CHARS_PER_TOKEN
        if {a, b} == {"orig", "twin"}:
            assert s1 == s2 < WINDOW * c_ and e1 == e2 > (len(names["orig"]) - LENGTH - WINDOW) * c_
            assert e["doc_loose_end"] == e["other_loose_end"] == e1 + END_SLACK  # no fingerprint after the chain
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
    assert edges["doc"].tolist() == sorted(edges["doc"].tolist())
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
    assert subset.tolist() == edges[np.isin(edges["doc"], some)].tolist()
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
    assert {(int(e["doc"]), int(e["other"])) for e in edges} <= qualified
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
        assert {int(e["other"]) for e in edges[edges["doc"] == d]} & set(copies) == {hub}
    # ...and the twins share their whole text, a region that contains the passage:
    # the later twin has one edge for the whole document, plus one for the passage
    # if a quote (of smaller id) is the hub of the passage rather than the twins.
    first, second = sorted([ids["orig"], ids["twin"]])
    twin_edges = edges[edges["doc"] == second]
    assert twin_edges["other"].tolist() == sorted({first, hub} if hub < second else {first})
    whole = twin_edges[twin_edges["other"] == first]
    assert len(whole) == 1 and whole["doc_start"][0] < WINDOW * CHARS_PER_TOKEN
    if hub != first:
        quote = twin_edges[twin_edges["other"] == hub]
        assert len(quote) == 1 and quote["doc_start"][0] >= PASSAGE_OFFSETS["orig"] * CHARS_PER_TOKEN
    # Comparisons stop at max_targets: with a single one, the later twin finds its
    # smallest candidate only.
    one = ClusteringParams(**{**PARAMS.to_dict(), "max_targets": 1})
    capped = cluster_range(index, PARAMS.comparator(index), 0, index.num_documents, one)
    assert capped[capped["doc"] == second]["other"].tolist() == [min(first, hub)]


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
    assert np.all(edges["other"] < edges["doc"])
    assert {(int(e["doc"]), int(e["other"])) for e in edges} <= possible_pairs(index)
    found = {frozenset((e["doc"], e["other"])) for e in edges_with_names(index, edges)}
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
    assert PARAMS.to_dict()["edit_rate"] == PARAMS.edit_rate == 0.05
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
    ranges = [r for r, _ in clustering.iter_edges(out)]
    assert sorted(ranges) == list(range(n_ranges))

    # A second run finds nothing to do and changes nothing.
    before = {name: os.path.getsize(os.path.join(out, name)) for name in os.listdir(out)}
    run_clustering(index_dir, out, PARAMS, n_workers=1)
    assert {name: os.path.getsize(os.path.join(out, name)) for name in os.listdir(out)} == before
    assert read_edges(out).tolist() == edges.tolist()

    # Different parameters are refused unless the directory is emptied.
    other = ClusteringParams(**{**PARAMS.to_dict(), "min_votes": 1})
    with pytest.raises(ValueError):
        run_clustering(index_dir, out, other, n_workers=1)
    run_clustering(index_dir, out, other, n_workers=1, delete_existing=True)
    assert clustering.read_params(out) == other
    check_edges(index, read_edges(out))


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
