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
    PASSAGE,
    PASSAGE_OFFSETS,
    SMALL_DOCS,
    UNRELATED,
    WINDOW,
    W,
    exact_token_span,
    write_corpus,
)

from deja_lu import comparators
from deja_lu.comparators import (
    FingerprintChainComparator,
    NbSharedFingerprintsComparator,
    cluster_rectangle,
    largest_cluster_weight,
    shared_fingerprints,
    shared_pairs,
)
from deja_lu.index_builder import build_index
from deja_lu.indexes import FORWARD_DTYPE, ForwardIndex, doc_name_order, encode_doc_names

COMPARATORS = [NbSharedFingerprintsComparator, FingerprintChainComparator]

# Short enough for the 40-token passage (about ten fingerprints) to be a near
# certain match while documents sharing nothing stay near zero: with the default
# edit rate the model expects about 3.5 fingerprints for 125 characters (k = 4, w = 6).
SHORT = 125.0
# A fragment length the twins (160 tokens, about 45 fingerprints) exceed by a wide
# margin: at about 7 characters per word (estimated from the corpus), 1000 characters
# would ask for more k-grams than they hold.
WHOLE = 700.0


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
    """Connected components over all pairs, as sets of point indices: neighbours
    differ by at most t_off in offset and by at most t_pos in position in one of
    the two documents (the second document's positions being pos + offset)."""
    n = len(pos)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i, j in itertools.combinations(range(n), 2):
        gap1 = abs(pos[i] - pos[j])
        gap2 = abs((pos[i] + offset[i]) - (pos[j] + offset[j]))
        if min(gap1, gap2) <= t_pos and abs(offset[i] - offset[j]) <= t_off:
            parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), set()).add(i)
    return {frozenset(g) for g in groups.values() if len(g) >= min_size}


def clusters_from_labels(labels):
    return {frozenset(np.flatnonzero(labels == c).tolist()) for c in set(labels.tolist()) - {-1}}


@pytest.mark.parametrize("t_pos, t_off, min_size", [(30, 30, 5), (10, 3, 2), (0, 0, 1), (5, 50, 3), (10, 150, 2)])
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


def test_cluster_rectangle_tolerates_an_insertion_in_either_document():
    # Ten matches every 10 characters, then an insertion of 60 characters in one
    # document, then ten more: the gap across the insertion is 70 in that document
    # and 10 in the other.  Swapping the documents maps (pos, offset) to
    # (pos + offset, -offset).
    pos1 = np.concatenate([np.arange(10) * 10, np.arange(10) * 10 + 160]).astype(np.int64)
    pos2 = np.concatenate([np.arange(10) * 10, np.arange(10) * 10 + 100]).astype(np.int64)
    one_cluster = [0] * 20
    two_clusters = [0] * 10 + [1] * 10
    for a, b in ((pos1, pos2), (pos2, pos1)):
        offset = b - a
        # The gap is measured in the document without the insertion: 10 <= 20.
        assert cluster_rectangle(a, offset, 20, 65, 2).tolist() == one_cluster
        # The insertion itself is judged by the offset threshold alone, whatever
        # the position threshold.
        assert cluster_rectangle(a, offset, 20, 59, 2).tolist() == two_clusters
        assert cluster_rectangle(a, offset, 100, 4, 2).tolist() == two_clusters
    # Matches in reverse order in the two documents: the gap in the second document
    # is taken in absolute value (here 30 in the first document, -10 in the second).
    pos = np.array([0, 30], dtype=np.int64)
    offset = np.array([100, 60], dtype=np.int64)  # second document: 100, 90
    assert cluster_rectangle(pos, offset, 12, 45, 2).tolist() == [0, 0]
    assert cluster_rectangle(pos, offset, 12, 35, 2).tolist() == [-1, -1]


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
    # Estimated from the corpus: pseudo-words of CHARS_PER_TOKEN - 1 characters plus a space.
    c = default.avg_chars_per_word
    assert c == pytest.approx(CHARS_PER_TOKEN, abs=0.05)
    verbatim = FingerprintChainComparator(small, edit_rate=0.0)
    lenient = FingerprintChainComparator(small, edit_rate=0.4)
    # Fewer tolerated edits: more fingerprints expected, so a higher score threshold.
    assert verbatim.min_score(1000.0) > default.min_score(1000.0) > lenient.min_score(1000.0)
    k, w = LENGTH, WINDOW
    expected = (1 - 0.4) ** k * (1000.0 / c - k + 1) * 2 / (w + 1)
    assert lenient._expected_fingerprints(1000.0) == pytest.approx(expected)
    assert verbatim._expected_fingerprints(1000.0) == pytest.approx((1000.0 / c - k + 1) * 2 / (w + 1))
    fixed = FingerprintChainComparator(small, avg_chars_per_word=5.5)
    assert fixed._expected_fingerprints(1000.0) == pytest.approx((1 - 0.05) ** k * (1000.0 / 5.5 - k + 1) * 2 / (w + 1))
    with pytest.raises(ValueError):
        FingerprintChainComparator(small, avg_chars_per_word=0.0)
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
    # The passage is too short to count as a 1500-character fragment.
    assert comparator.compare("quote-a", "quote-b", 1500.0) < 0.05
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
    """Five documents over the same 20 fingerprints, differing only in positions:
    ``block`` holds them every 10 characters from 0, ``shifted`` the same from 500,
    ``split`` in two halves 5 000 apart, ``scattered`` 1 000 apart (no two within
    the default thresholds), ``inserted`` as ``block`` with 60 characters inserted
    after the tenth (a gap of 70 there against 10 in ``block``)."""
    layouts = {
        "block": np.arange(N_FP) * STEP,
        "shifted": np.arange(N_FP) * STEP + 500,
        "split": np.concatenate([np.arange(10) * STEP, np.arange(10) * STEP + 5000]),
        "scattered": np.arange(N_FP) * 1000,
        "inserted": np.concatenate([np.arange(10) * STEP, np.arange(10) * STEP + 160]),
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


def test_chain_tolerates_an_insertion_in_either_document(positions):
    # With a position threshold below the 70-character gap of "inserted", the gap
    # is measured in "block" (10) whichever document comes first; the insertion
    # (60 characters) is judged by the offset threshold alone.
    tight = FingerprintChainComparator(positions, position_threshold=20, offset_threshold=65)
    assert tight.raw_score("block", "inserted") == tight.raw_score("inserted", "block") == N_FP
    strict = FingerprintChainComparator(positions, position_threshold=20, offset_threshold=59)
    assert strict.raw_score("block", "inserted") == strict.raw_score("inserted", "block") == 10
    # Spans: one chain covering all 20 fingerprints on both sides, either way round.
    (c,) = tight.chains("inserted", "block", SHORT)
    assert (c["start1"], c["end1"], c["start2"], c["end2"]) == (0, 251, 0, 191)
    (c,) = tight.chains("block", "inserted", SHORT)
    assert (c["start1"], c["end1"], c["start2"], c["end2"]) == (0, 191, 0, 251)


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


def test_chains_report_spans_in_both_documents(positions):
    chain = FingerprintChainComparator(positions)
    last = (N_FP - 1) * STEP
    # block vs shifted: one chain covering everything, offset by 500 in the second;
    # a span runs from the first matched position to the last one, plus one.
    (c,) = chain.chains("block", "shifted", SHORT)
    assert (c["start1"], c["end1"]) == (0, last + 1)
    assert (c["start2"], c["end2"]) == (500, 500 + last + 1)
    assert c["n_fingerprints"] == N_FP and c["score"] == N_FP
    # block vs split: two chains of ten, in position order of block.
    chains = chain.chains("block", "split", 60.0)
    assert len(chains) == 2
    assert chains["start1"].tolist() == [0, 10 * STEP]
    assert chains["end1"].tolist() == [9 * STEP + 1, last + 1]
    assert chains["start2"].tolist() == [0, 5000]
    assert chains["end2"].tolist() == [9 * STEP + 1, 5000 + 9 * STEP + 1]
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
        assert PASSAGE_OFFSETS[a] * c_ <= c["start1"] < c["end1"] <= (PASSAGE_OFFSETS[a] + 40) * c_
        assert PASSAGE_OFFSETS[b] * c_ <= c["start2"] < c["end2"] <= (PASSAGE_OFFSETS[b] + 40) * c_
        assert c["start1"] % c_ == 0 and c["start2"] % c_ == 0  # starts fall on token boundaries
    # Twins: one chain spanning (almost) the whole document.
    (c,) = chain.chains("orig", "twin", WHOLE)
    assert c["start1"] == c["start2"] < WINDOW * c_
    assert c["end1"] == c["end2"] > (len(docs["orig"]) - LENGTH - WINDOW) * c_
    # pair-b copies tokens 100:130 of pair-a at offset 50.
    (c,) = chain.chains("pair-b", "pair-a", SHORT)
    assert 50 * c_ <= c["start1"] < c["end1"] <= 80 * c_
    assert 100 * c_ <= c["start2"] < c["end2"] <= 130 * c_
    for name in UNRELATED:
        assert len(chain.chains("orig", name, SHORT)) == 0


def test_chains_with_exact_bounds_settle_the_spans_against_the_texts(small):
    chain = FingerprintChainComparator(small)
    docs = dict(SMALL_DOCS)
    for a, b in itertools.combinations(sorted(PASSAGE_OFFSETS), 2):
        if {a, b} == {"orig", "twin"}:
            continue
        (recorded,) = chain.chains(a, b, SHORT)
        (c,) = chain.chains(a, b, SHORT, exact_bounds=True)
        expected = exact_token_span(docs[a], docs[b], PASSAGE_OFFSETS[a], PASSAGE_OFFSETS[b], 40)
        assert (c["start1"], c["end1"], c["start2"], c["end2"]) == expected, (a, b)
        assert (c["score"], c["n_fingerprints"]) == (recorded["score"], recorded["n_fingerprints"])
        assert c["start1"] <= recorded["start1"] and c["end1"] >= recorded["end1"]
        # The settled spans cut the same words out of both documents, the passage among them.
        text_a, text_b = " ".join(docs[a]), " ".join(docs[b])
        assert text_a[c["start1"] : c["end1"]] == text_b[c["start2"] : c["end2"]]
        assert " ".join(PASSAGE) in text_a[c["start1"] : c["end1"]]
    # The twins: the whole document.
    (c,) = chain.chains("orig", "twin", WHOLE, exact_bounds=True)
    assert (c["start1"], c["end1"], c["start2"], c["end2"]) == (0, len(" ".join(docs["orig"])), 0, len(" ".join(docs["twin"])))
    # chains_many agrees, document by document; chains without exact bounds are unchanged.
    many = chain.chains_many("orig", ["quote-a", "solo-1", "twin"], SHORT, exact_bounds=True)
    assert [m.tolist() for m in many] == [chain.chains("orig", n, SHORT, exact_bounds=True).tolist() for n in ("quote-a", "solo-1", "twin")]
    assert len(many[1]) == 0
