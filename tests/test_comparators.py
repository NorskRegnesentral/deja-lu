"""Tests of deja_lu.comparators: the numba kernels against brute force, and the two
comparators on the small synthetic corpus of ``test_retrieval`` (whose reuse
relations are known) plus a hand-built index with controlled positions.
"""

import itertools

import numpy as np
import pytest
from test_retrieval import (
    CHARS_PER_TOKEN,
    K_SMALL,
    LENGTH,
    PASSAGE_OFFSETS,
    SMALL_DOCS,
    UNRELATED,
    WINDOW,
    W,
    write_corpus,
)

from deja_lu import comparators
from deja_lu.comparators import (
    FingerprintChainComparator,
    NbSharedFingerprintsComparator,
    cluster_rectangle,
    largest_cluster_weight,
    loose_ends,
    shared_fingerprints,
    shared_pairs,
)
from deja_lu.index_builder import build_index
from deja_lu.indexes import FORWARD_DTYPE, ForwardIndex, doc_name_order, encode_doc_names

COMPARATORS = [NbSharedFingerprintsComparator, FingerprintChainComparator]

# Short enough for the 40-token passage (about ten fingerprints) to be a near
# certain match while documents sharing nothing stay near zero.
SHORT = 120.0
# A fragment length the twins (160 tokens, about 45 fingerprints) exceed by a wide
# margin: the model counts 5.5 characters per word, so 1000 characters would ask for
# more k-grams than they hold.
WHOLE = 700.0
# Without a fingerprint after a chain, its loose end is this far past its strict
# end: (k + w) average words of 5.5 characters.
END_SLACK = round((LENGTH + WINDOW) * 5.5)


# ------------------------------------------------------------------- kernels


def random_doc(rng, n, vocab):
    fp = np.sort(rng.integers(0, vocab, size=n)).astype(np.uint32)
    pos = rng.permutation(10 * n)[:n].astype(np.int64)
    return fp, pos


@pytest.mark.parametrize("seed", range(5))
def test_shared_fingerprints_and_pairs_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    fp1, pos1 = random_doc(rng, 60, vocab=40)  # small vocabulary: many repeats
    fp2, pos2 = random_doc(rng, 45, vocab=40)

    assert shared_fingerprints(fp1, fp2).tolist() == np.intersect1d(fp1, fp2).tolist()

    fp, p1, p2 = shared_pairs(fp1, pos1, fp2, pos2)
    expected = {
        (int(a), int(x), int(y))
        for (a, x), (b, y) in itertools.product(zip(fp1, pos1), zip(fp2, pos2))
        if a == b
    }
    got = list(zip(fp.tolist(), p1.tolist(), p2.tolist()))
    assert len(got) == len(expected)
    assert set(got) == expected
    assert p1.dtype == p2.dtype == np.int64

    # min_shared counts distinct shared fingerprints: all rows up to it, none beyond.
    n_shared = len(np.intersect1d(fp1, fp2))
    assert shared_pairs(fp1, pos1, fp2, pos2, n_shared)[0].tolist() == fp.tolist()
    assert len(shared_pairs(fp1, pos1, fp2, pos2, n_shared + 0.5)[0]) == 0


def test_shared_kernels_on_empty_and_disjoint_inputs():
    empty = np.empty(0, dtype=np.uint32)
    a = np.array([1, 2, 2, 5], dtype=np.uint32)
    b = np.array([3, 4, 6], dtype=np.uint32)
    assert shared_fingerprints(a, empty).tolist() == []
    assert shared_fingerprints(a, b).tolist() == []
    fp, p1, p2 = shared_pairs(a, np.arange(4), b, np.arange(3))
    assert len(fp) == len(p1) == len(p2) == 0
    fp, p1, p2 = shared_pairs(a, np.arange(4), a, np.arange(4))
    # fingerprint 2 occurs twice on each side: 2 * 2 pairs, plus one each for 1 and 5.
    assert len(fp) == 6


def brute_force_rectangle(pos, offset, t_pos, t_off, min_size):
    """Connected components over all pairs, as sets of point indices."""
    n = len(pos)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i, j in itertools.combinations(range(n), 2):
        if abs(pos[i] - pos[j]) <= t_pos and abs(offset[i] - offset[j]) <= t_off:
            parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), set()).add(i)
    return {frozenset(g) for g in groups.values() if len(g) >= min_size}


def clusters_from_labels(labels):
    return {frozenset(np.flatnonzero(labels == c).tolist()) for c in set(labels.tolist()) - {-1}}


@pytest.mark.parametrize("t_pos, t_off, min_size", [(30, 30, 5), (10, 3, 2), (0, 0, 1), (5, 50, 3)])
@pytest.mark.parametrize("seed", range(3))
def test_cluster_rectangle_matches_brute_force(seed, t_pos, t_off, min_size):
    rng = np.random.default_rng(seed)
    n = 150
    # A few dense diagonal runs plus uniform noise, with repeated positions.
    pos = np.concatenate([np.arange(20) + 100, np.arange(25) * 2 + 300, rng.integers(0, 500, size=n - 45)])
    offset = np.concatenate([np.full(20, 7), rng.integers(-2, 3, size=25) + 50, rng.integers(-200, 200, size=n - 45)])
    labels = cluster_rectangle(pos.astype(np.int64), offset.astype(np.int64), t_pos, t_off, min_size)
    assert labels.dtype == np.int32 and len(labels) == n
    expected = brute_force_rectangle(pos.tolist(), offset.tolist(), t_pos, t_off, min_size)
    assert clusters_from_labels(labels) == expected
    kept = sorted(set(labels.tolist()) - {-1})
    assert kept == list(range(len(kept)))  # labels are 0, 1, ... with no gaps


def test_cluster_rectangle_empty_and_all_noise():
    empty = np.empty(0, dtype=np.int64)
    assert cluster_rectangle(empty, empty, 30, 30, 5).tolist() == []
    pos = np.array([0, 100, 200, 300], dtype=np.int64)
    assert cluster_rectangle(pos, pos, 30, 30, 2).tolist() == [-1, -1, -1, -1]
    assert cluster_rectangle(pos, pos, 30, 30, 1).tolist() == [0, 1, 2, 3]


def test_largest_cluster_weight_counts_each_fingerprint_once_per_cluster():
    labels = np.array([0, 0, 0, 1, 1, -1], dtype=np.int32)
    fp = np.array([5, 5, 6, 7, 8, 9], dtype=np.uint32)
    weights = np.array([1.0, 1.0, 2.0, 3.0, 4.0, 10.0])
    # cluster 0: fp 5 counted once (1) + fp 6 (2) = 3; cluster 1: 3 + 4 = 7; noise ignored.
    assert largest_cluster_weight(labels, fp, weights) == 7.0
    assert largest_cluster_weight(np.full(6, -1, dtype=np.int32), fp, weights) == 0.0
    assert largest_cluster_weight(np.zeros(6, dtype=np.int32), fp, weights) == 20.0
    empty = np.empty(0, dtype=np.int32)
    assert largest_cluster_weight(empty, empty.astype(np.uint32), empty.astype(np.float64)) == 0.0


# -------------------------------------------------------------- small corpus


@pytest.fixture(scope="module")
def small_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("small")
    corpus = write_corpus(root / "corpus.jsonl", SMALL_DOCS)
    build_index(corpus, str(root / "index"), LENGTH, WINDOW, n_workers=1, nb_heads=K_SMALL, compact_index=False).close()
    return str(root / "index")


@pytest.fixture(scope="module")
def small(small_dir):
    index = ForwardIndex(small_dir)
    yield index
    index.close()


@pytest.fixture(params=COMPARATORS, ids=lambda c: c.__name__)
def comparator(request, small):
    return request.param(small)


def n_fingerprints(tokens):
    return len(np.unique(W.get_winnowed_fingerprints(" ".join(tokens))[0]))


def test_constructor_accepts_a_path_and_validates(small_dir):
    comp = NbSharedFingerprintsComparator(small_dir)
    try:
        assert comp.index.num_documents == len(SMALL_DOCS)
        assert comp.compare("orig", "twin", WHOLE) > 0.95
    finally:
        comp.close()
    with pytest.raises(ValueError):
        NbSharedFingerprintsComparator(small_dir, dispersion=0.0)
    with pytest.raises(ValueError):
        FingerprintChainComparator(small_dir, min_cluster_size=0)
    with pytest.raises(ValueError):
        FingerprintChainComparator(small_dir, edit_rate=1.0)


def test_edit_rate_sets_the_tolerance_of_the_threshold(small):
    default = FingerprintChainComparator(small)
    assert default.edit_rate == comparators.DEFAULT_EDIT_RATE == 0.05
    verbatim = FingerprintChainComparator(small, edit_rate=0.0)
    lenient = FingerprintChainComparator(small, edit_rate=0.2)
    # Fewer tolerated edits: more fingerprints expected, so a higher score threshold.
    assert verbatim.min_score(1000.0) > default.min_score(1000.0) > lenient.min_score(1000.0)
    k, w = LENGTH, WINDOW
    expected = (1 - 0.2) ** k * (1000.0 / 5.5 - k + 1) * 2 / (w + 1)
    assert lenient._expected_fingerprints(1000.0) == pytest.approx(expected)
    assert verbatim._expected_fingerprints(1000.0) == pytest.approx((1000.0 / 5.5 - k + 1) * 2 / (w + 1))
    # The same raw score is less of a match under a stricter tolerance.
    score = default.min_score(1000.0)
    assert verbatim._to_probability(score, 1000.0) < 0.5 < lenient._to_probability(score, 1000.0)


def test_twin_is_a_certain_match_and_unrelated_documents_are_not(comparator):
    assert comparator.compare("orig", "twin", WHOLE) > 0.95
    assert comparator.compare("orig", "orig", WHOLE) > 0.95
    for a, b in itertools.combinations(sorted(UNRELATED), 2):
        assert comparator.compare(a, b, SHORT) < 0.05
        assert comparator.raw_score(a, b) == 0.0
    for name in UNRELATED:
        assert comparator.compare(name, name, SHORT) > 0.99


def test_shared_passage_links_every_copy(comparator):
    copies = sorted(PASSAGE_OFFSETS)
    for a, b in itertools.combinations(copies, 2):
        assert comparator.compare(a, b, SHORT) > 0.9, (a, b)
    # The passage is too short to count as a 1000-character fragment.
    assert comparator.compare("quote-a", "quote-b", 1000.0) < 0.05
    for name in UNRELATED:
        assert comparator.compare("quote-a", name, SHORT) < 0.05


def test_reuse_between_two_documents(comparator):
    assert comparator.compare("pair-a", "pair-b", SHORT) > 0.9
    assert comparator.compare("pair-a", "quote-a", SHORT) < 0.05
    assert comparator.compare("pair-b", "orig", SHORT) < 0.05


def test_probability_decreases_with_the_fragment_length(comparator):
    lengths = [60.0, 120.0, 250.0, 500.0, 1000.0, 2000.0]
    probs = [comparator.compare("orig", "quote-a", L) for L in lengths]
    assert probs == sorted(probs, reverse=True)
    assert probs[0] > 0.99 and probs[-1] < 1e-6
    assert all(0.0 <= p <= 1.0 for p in probs)


def test_nb_shared_raw_score_is_the_number_of_shared_fingerprints(small):
    comp = NbSharedFingerprintsComparator(small)
    docs = dict(SMALL_DOCS)
    for a, b in [("orig", "twin"), ("orig", "quote-a"), ("pair-a", "pair-b"), ("solo-1", "solo-1")]:
        fa = small.forward(small.doc_id(a))["fp"]
        fb = small.forward(small.doc_id(b))["fp"]
        assert comp.raw_score(a, b) == len(np.intersect1d(fa, fb))
        assert comp.raw_score(a, b) == comp.raw_score(b, a)
    assert comp.raw_score("orig", "twin") == n_fingerprints(docs["orig"])
    shared = docs["pair-a"][100:130]
    assert comp.raw_score("pair-a", "pair-b") >= n_fingerprints(shared)


def test_chain_raw_score_is_bounded_by_the_shared_count(small):
    chain = FingerprintChainComparator(small)
    plain = NbSharedFingerprintsComparator(small)
    names = [name for name, _ in SMALL_DOCS]
    for a, b in itertools.combinations_with_replacement(names, 2):
        assert 0.0 <= chain.raw_score(a, b) <= plain.raw_score(a, b), (a, b)
    # The passage is one contiguous block, so the chain keeps all of it.
    assert chain.raw_score("orig", "quote-a") == plain.raw_score("orig", "quote-a")
    assert chain.raw_score("orig", "twin") == plain.raw_score("orig", "twin")


def test_names_and_ids_agree_and_compare_many_matches_compare(comparator):
    index = comparator.index
    names = [name for name, _ in SMALL_DOCS]
    ids = [index.doc_id(n) for n in names]
    for L in (SHORT, 1000.0):
        singles = [comparator.compare("orig", n, L) for n in names]
        assert singles == [comparator._compare(index.doc_id("orig"), d, L) for d in ids]
        many = comparator.compare_many("orig", names, L)
        assert isinstance(many, np.ndarray) and many.shape == (len(names),)
        assert many.tolist() == pytest.approx(singles)
        assert comparator._compare_many(index.doc_id("orig"), ids, L).tolist() == pytest.approx(singles)
    assert comparator.compare_many("orig", [], SHORT).tolist() == []
    with pytest.raises(KeyError):
        comparator.compare("orig", "no-such-document")


def test_rarity_weighting_discounts_frequent_fingerprints(small):
    for cls in COMPARATORS:
        plain, rare = cls(small), cls(small, rarity_weighted=True)
        assert rare.weighting.extra_dispersion > 0
        assert rare._score_dispersion > plain._score_dispersion
        # The passage fingerprints sit in five documents: below-average weight.
        assert rare.raw_score("orig", "quote-a") < plain.raw_score("orig", "quote-a")
        # Fingerprints unique to one document: above-average weight.
        assert rare.raw_score("solo-1", "solo-1") > plain.raw_score("solo-1", "solo-1")
        assert rare.compare("orig", "twin", 500.0) > 0.99
        assert rare.compare("solo-1", "solo-2", SHORT) < 0.05
    # The weights themselves are ordered by document frequency and average 1.
    weighting = comparators.RarityWeighting(small)
    df = np.asarray(small.df)
    w = weighting(np.arange(small.num_fingerprints))
    assert np.all(w[df == 1] > w[df == 2].max()) and np.all(w[df == 2] > w[df == 5].max())
    assert np.average(w, weights=df) == pytest.approx(1.0)


# --------------------------------------------------------- controlled positions

N_FP = 20
STEP = 10  # characters between consecutive fingerprints of "block"


def positions_index(path):
    """Four documents over the same 20 fingerprints, differing only in positions:
    ``block`` holds them every 10 characters from 0, ``shifted`` the same from 500,
    ``split`` in two halves 5 000 apart, ``scattered`` 1 000 apart (no two within
    the default thresholds)."""
    layouts = {
        "block": np.arange(N_FP) * STEP,
        "shifted": np.arange(N_FP) * STEP + 500,
        "split": np.concatenate([np.arange(10) * STEP, np.arange(10) * STEP + 5000]),
        "scattered": np.arange(N_FP) * 1000,
    }
    # ForwardIndex.save wants the documents in doc id order (by name hash).
    encoded = encode_doc_names(list(layouts))
    names = [encoded[i].decode("utf-8") for i in doc_name_order(encoded)]
    entries, bounds = [], [0]
    for name in names:
        entries.extend(zip(range(N_FP), layouts[name].tolist()))
        bounds.append(len(entries))
    ForwardIndex.save(
        path,
        meta=W.to_metadata(),
        doc_names=names,
        fingerprints=(np.arange(N_FP, dtype=np.uint64) + 1) * 1000,
        forward_bounds=np.array(bounds, dtype=np.uint64),
        forward_entries=np.array(entries, dtype=FORWARD_DTYPE),
        df=np.full(N_FP, len(layouts), dtype=np.uint32),
        heads=np.tile([0, 1], N_FP).astype(np.uint32),
        k=2,
    )
    return ForwardIndex(path)


@pytest.fixture(scope="module")
def positions(tmp_path_factory):
    index = positions_index(str(tmp_path_factory.mktemp("positions")))
    yield index
    index.close()


def test_chain_ignores_scattered_matches_but_not_shifted_ones(positions):
    plain = NbSharedFingerprintsComparator(positions)
    chain = FingerprintChainComparator(positions)
    for other in ("shifted", "split", "scattered"):
        assert plain.raw_score("block", other) == N_FP
    assert chain.raw_score("block", "shifted") == N_FP
    assert chain.raw_score("block", "split") == 10  # the larger of two equal clusters
    assert chain.raw_score("block", "scattered") == 0.0
    assert chain.raw_score("scattered", "block") == 0.0
    # Wide enough thresholds reconnect the pieces.
    wide = FingerprintChainComparator(positions, position_threshold=1000, offset_threshold=1000)
    assert wide.raw_score("block", "scattered") == N_FP
    assert FingerprintChainComparator(positions, offset_threshold=5000).raw_score("block", "split") == N_FP
    # A cluster below min_cluster_size is noise.
    assert FingerprintChainComparator(positions, min_cluster_size=11).raw_score("block", "split") == 0.0
    assert FingerprintChainComparator(positions, min_cluster_size=10).raw_score("block", "split") == 10


# ------------------------------------------------------------------- chains


def test_cluster_summaries_match_brute_force():
    rng = np.random.default_rng(42)
    n = 200
    labels = rng.integers(-1, 6, size=n).astype(np.int32)
    fp = rng.integers(0, 30, size=n).astype(np.uint32)
    p1, p2 = rng.integers(0, 1000, size=n), rng.integers(0, 1000, size=n)
    weights = rng.random(n)
    weight, n_fp, lo1, hi1, lo2, hi2 = comparators.cluster_summaries(labels, fp, p1, p2, weights)
    assert len(weight) == labels.max() + 1
    for c in range(labels.max() + 1):
        rows = np.flatnonzero(labels == c)
        _, first = np.unique(fp[rows], return_index=True)
        assert weight[c] == pytest.approx(weights[rows[first]].sum())
        assert n_fp[c] == len(first)
        assert (lo1[c], hi1[c], lo2[c], hi2[c]) == (p1[rows].min(), p1[rows].max(), p2[rows].min(), p2[rows].max())
    assert comparators.largest_cluster_weight(labels, fp, weights) == pytest.approx(weight.max())


def test_min_score_inverts_the_probability(small):
    comp = FingerprintChainComparator(small)
    for L in (SHORT, 1000.0):
        for p in (0.05, 0.5, 0.95):
            score = comp.min_score(L, p)
            assert score > 0.0
            assert comp._to_probability(score, L) == pytest.approx(p)
    assert comp.min_score(SHORT, 0.5) < comp.min_score(1000.0, 0.5)
    with pytest.raises(ValueError):
        comp.min_score(SHORT, 1.0)


def test_loose_ends_are_the_next_fingerprint_or_a_slack_past_the_strict_end():
    slack = 55  # (k + w) average words for k = 4, w = 6
    positions = np.array([0, 30, 60, 1000, 2000], dtype=np.int64)
    last = np.array([0, 60, 1000, 2000, 500], dtype=np.int64)
    assert loose_ends(last, positions, slack).tolist() == [30, 1000, 2000, 2056, 1000]
    assert loose_ends(np.array([7]), np.empty(0, np.int64), slack).tolist() == [63]
    assert len(loose_ends(np.empty(0, np.int64), positions, slack)) == 0
    assert np.all(loose_ends(last, positions, slack) >= last + 1)  # never before the strict end


def test_chains_report_spans_in_both_documents(positions):
    chain = FingerprintChainComparator(positions)
    assert chain._loose_end_slack == END_SLACK
    last = (N_FP - 1) * STEP
    # block vs shifted: one chain covering everything, offset by 500 in the second;
    # neither document has a fingerprint after the chain, so the loose ends fall
    # back to the slack.
    (c,) = chain.chains("block", "shifted", SHORT)
    assert (c["start1"], c["strict_end1"], c["loose_end1"]) == (0, last + 1, last + 1 + END_SLACK)
    assert (c["start2"], c["strict_end2"], c["loose_end2"]) == (500, 500 + last + 1, 500 + last + 1 + END_SLACK)
    assert c["n_fingerprints"] == N_FP and c["weight"] == N_FP
    # block vs split: two chains of ten, in position order of block.  The first
    # ends loosely at the next fingerprint: 10 characters on in block, but 5 000
    # characters away in split.
    chains = chain.chains("block", "split", 60.0)
    assert len(chains) == 2
    assert chains["start1"].tolist() == [0, 10 * STEP]
    assert chains["strict_end1"].tolist() == [9 * STEP + 1, last + 1]
    assert chains["loose_end1"].tolist() == [10 * STEP, last + 1 + END_SLACK]
    assert chains["start2"].tolist() == [0, 5000]
    assert chains["strict_end2"].tolist() == [9 * STEP + 1, 5000 + 9 * STEP + 1]
    assert chains["loose_end2"].tolist() == [5000, 5000 + 9 * STEP + 1 + END_SLACK]
    assert chains["n_fingerprints"].tolist() == [10, 10]
    # Too short a fragment for either half at 1000 characters; nothing for scattered matches.
    assert len(chain.chains("block", "split", 1000.0)) == 0
    assert len(chain.chains("block", "scattered", 60.0)) == 0
    # chains_many and the entry-level API agree with chains.
    many = chain.chains_many("block", ["shifted", "split", "scattered"], 60.0)
    assert [m.tolist() for m in many] == [
        chain.chains("block", n, 60.0).tolist() for n in ("shifted", "split", "scattered")
    ]
    i = positions.doc_id
    direct = chain.chains_of_entries(positions.forward(i("block")), positions.forward(i("split")), 60.0)
    assert direct.tolist() == chains.tolist()
    assert chain.chains_many("block", [], 60.0) == []


def test_chains_on_the_small_corpus(small):
    chain = FingerprintChainComparator(small)
    docs = dict(SMALL_DOCS)
    c_ = CHARS_PER_TOKEN
    # The passage: one chain per pair of copies, inside the known offsets.  The
    # twins share the whole document, not just the passage: checked separately.
    for a, b in itertools.combinations(sorted(PASSAGE_OFFSETS), 2):
        if {a, b} == {"orig", "twin"}:
            continue
        chains = chain.chains(a, b, SHORT)
        assert len(chains) == 1, (a, b)
        (c,) = chains
        assert PASSAGE_OFFSETS[a] * c_ <= c["start1"] < c["strict_end1"] <= (PASSAGE_OFFSETS[a] + 40) * c_
        assert PASSAGE_OFFSETS[b] * c_ <= c["start2"] < c["strict_end2"] <= (PASSAGE_OFFSETS[b] + 40) * c_
        assert c["strict_end1"] <= c["loose_end1"] and c["strict_end2"] <= c["loose_end2"]
        assert c["start1"] % c_ == 0 and c["start2"] % c_ == 0  # starts fall on token boundaries
    # Twins: one chain spanning (almost) the whole document.
    (c,) = chain.chains("orig", "twin", WHOLE)
    assert c["start1"] == c["start2"] < WINDOW * c_
    assert c["strict_end1"] == c["strict_end2"] > (len(docs["orig"]) - LENGTH - WINDOW) * c_
    assert c["loose_end1"] == c["loose_end2"] == c["strict_end1"] + END_SLACK  # no fingerprint after it
    # pair-b copies tokens 100:130 of pair-a at offset 50.
    (c,) = chain.chains("pair-b", "pair-a", SHORT)
    assert 50 * c_ <= c["start1"] < c["strict_end1"] <= 80 * c_ and c["strict_end1"] <= c["loose_end1"]
    assert 100 * c_ <= c["start2"] < c["strict_end2"] <= 130 * c_ and c["strict_end2"] <= c["loose_end2"]
    for name in UNRELATED:
        assert len(chain.chains("orig", name, SHORT)) == 0
