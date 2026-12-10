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
    """(doc, other) pairs, other < doc, that must be found: for every document of
    a group, the K smallest ids of the group below it (the only ones the heads
    of a fingerprint shared by the whole group can point at)."""
    pairs = set()
    for group in groups(index):
        for i, d in enumerate(group):
            for e in group[: min(i, K)]:
                pairs.add((d, e))
    return pairs


def possible_pairs(index):
    """(doc, other) pairs within a group: the only legitimate edges.  Fingerprints of
    windows straddling a passage boundary are shared by a subset of the copies, whose
    heads may point at larger ids than the K smallest of the group."""
    return {(d, e) for group in groups(index) for d, e in itertools.combinations(group[::-1], 2)}


def check_edges(index, edges):
    names = dict(SMALL_DOCS)
    assert edges.dtype == EDGE_DTYPE
    assert np.all(edges["other"] < edges["doc"])
    pairs = {(int(e["doc"]), int(e["other"])) for e in edges}
    assert len(pairs) == len(edges), "one edge per pair on this corpus"
    assert expected_pairs(index) <= pairs <= possible_pairs(index)
    for e in edges_with_names(index, edges):
        a, b = e["doc"], e["other"]
        assert a not in UNRELATED and b not in UNRELATED
        (s1, e1), (s2, e2) = e["doc_span"], e["other_span"]
        assert s1 < e1 and s2 < e2 and e["weight"] > 0
        c_ = CHARS_PER_TOKEN
        if {a, b} == {"orig", "twin"}:
            assert s1 == s2 < WINDOW * c_ and e1 == e2 >= (len(names["orig"]) - LENGTH - WINDOW) * c_
        elif a in PASSAGE_OFFSETS and b in PASSAGE_OFFSETS:
            assert PASSAGE_OFFSETS[a] * c_ <= s1 and e1 <= (PASSAGE_OFFSETS[a] + 40) * c_ + END_SLACK
            assert PASSAGE_OFFSETS[b] * c_ <= s2 and e2 <= (PASSAGE_OFFSETS[b] + 40) * c_ + END_SLACK
        else:  # pair-b copies pair-a[100:130] at offset 50
            span_b, span_a = ((s1, e1), (s2, e2)) if a == "pair-b" else ((s2, e2), (s1, e1))
            assert 50 * c_ <= span_b[0] and span_b[1] <= 80 * c_ + END_SLACK
            assert 100 * c_ <= span_a[0] and span_a[1] <= 130 * c_ + END_SLACK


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


def test_seed_extractors(index):
    assert index.min_df == 2
    df = np.asarray(index.df)
    assert df.min() >= 2
    rare = ClusteringParams(**{**PARAMS.to_dict(), "max_df": 2})  # the orig/twin and pair fingerprints only
    for params in (PARAMS, rare):
        window, every = WindowMinDf(params), AllFingerprints(params)
        for d in range(index.num_documents):
            fp = index.forward(d)["fp"]
            eligible = fp[df[fp] <= params.max_df]
            assert set(every.select(fp, df[fp]).tolist()) == set(eligible.tolist())
            seeds = window.select(fp, df[fp])
            assert set(seeds.tolist()) <= set(eligible.tolist())
            assert len(seeds) == len(set(seeds.tolist()))
            # One seed per window of omega eligible fingerprints at most, at least one if any.
            assert len(seeds) <= max(len(eligible) - params.omega + 1, 1)
            assert (len(seeds) > 0) == (len(eligible) > 0)
    # Deterministic toy case: minima (ties by smallest id) of windows of 3 over the
    # eligible fingerprints [5, 9, 1, 7, 3] (fp 8 is boilerplate).
    fp_ids = np.array([5, 9, 1, 7, 3, 8], dtype=np.uint64)
    dfs = np.array([4, 2, 3, 9, 2, 10_001], dtype=np.uint32)
    assert WindowMinDf(ClusteringParams(omega=3)).select(fp_ids, dfs).tolist() == [9, 3]
    assert WindowMinDf(ClusteringParams(omega=2)).select(fp_ids, dfs).tolist() == [9, 1, 3]
    assert WindowMinDf(ClusteringParams(omega=10)).select(fp_ids, dfs).tolist() == [3]
    assert AllFingerprints(ClusteringParams()).select(fp_ids, dfs).tolist() == [5, 9, 1, 7, 3]
    assert WindowMinDf(ClusteringParams(omega=3)).select(fp_ids[:0], dfs[:0]).tolist() == []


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
    with pytest.raises(ValueError):
        ClusteringParams(seeds="random")
    with pytest.raises(ValueError):
        ClusteringParams(min_votes=0)
    assert ClusteringParams(min_votes=0.5).min_votes == 0.5
    with pytest.raises(ValueError):
        ClusteringParams(head_length=0)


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
