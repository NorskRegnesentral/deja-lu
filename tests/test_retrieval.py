"""Retrieval tests on indexes built from synthetic corpora with known text reuse.

The small corpus has ten documents of pseudo-words with a controlled amount of
copying between them (a passage shared by several documents, a full duplicate, a
reuse between two otherwise unrelated documents).  A query text is resolved by
winnowing it, looking its fingerprints up, and scanning the forward index of every
document (the brute-force equivalent of posting lists, which the index does not
store); the document frequencies and posting heads are checked against the same
brute force.  Both indexes are partial (every fingerprint kept), so that singleton
fingerprints can be queried; a final index of the small corpus checks what the
finalisation keeps.  The large corpus is random and only there to span many
fingerprint blocks of the two-level lookup and several shards and merge ranges.
"""

import json
from collections import Counter

import numpy as np
import pytest

from deja_lu import winnower
from deja_lu.index_builder import ShardBuffer, build_index
from deja_lu.indexes import FINGERPRINT_BLOCK, ForwardIndex

LENGTH, WINDOW = 4, 6
W = winnower.Winnower(length=LENGTH, window_size=WINDOW)
K_SMALL = 3  # between the 2 copies of "orig" (padding) and the 5 of the passage (truncation)


def pseudo_words(rng, n, vocab=3000):
    return [f"w{k:05d}" for k in rng.integers(0, vocab, size=n)]


def build_small_corpus():
    """Ten documents as (name, tokens) with known reuse relations.

    - the 40-token PASSAGE appears in "orig" (at offset 60), "quote-a" (20),
      "quote-b" (at the very end, 90) and "quote-c" (at the very start, 0);
    - "twin" is a verbatim copy of "orig";
    - "pair-b" copies 30 tokens of "pair-a" (its tokens 100:130, at offset 50);
    - "solo-1", "solo-2" and "dokument-ø" share nothing with anyone.
    """
    rng = np.random.default_rng(12345)
    passage = pseudo_words(rng, 40)
    orig = pseudo_words(rng, 60) + passage + pseudo_words(rng, 60)
    pair_a = pseudo_words(rng, 180)
    docs = [
        ("orig", orig),
        ("twin", list(orig)),
        ("quote-a", pseudo_words(rng, 20) + passage + pseudo_words(rng, 100)),
        ("quote-b", pseudo_words(rng, 90) + passage),
        ("quote-c", passage + pseudo_words(rng, 80)),
        ("pair-a", pair_a),
        ("pair-b", pseudo_words(rng, 50) + pair_a[100:130] + pseudo_words(rng, 50)),
        ("solo-1", pseudo_words(rng, 120)),
        ("solo-2", pseudo_words(rng, 200)),
        ("dokument-ø", pseudo_words(rng, 150)),
    ]
    return docs, passage


SMALL_DOCS, PASSAGE = build_small_corpus()
PASSAGE_OFFSETS = {"orig": 60, "twin": 60, "quote-a": 20, "quote-b": 90, "quote-c": 0}  # in tokens
UNRELATED = {"solo-1", "solo-2", "dokument-ø"}
CHARS_PER_TOKEN = 7  # a pseudo-word "w00000" and its space: character offset = 7 * token index


def write_corpus(path, docs):
    with open(path, "w", encoding="utf-8") as f:
        for name, tokens in docs:
            f.write(json.dumps({"id": name, "text": " ".join(tokens)}, ensure_ascii=False) + "\n")
    return str(path)


def postings(index):
    """{fingerprint id: sorted doc ids} brute-forced from the forward index."""
    result = {}
    for d in range(index.num_documents):
        for f in np.unique(index.forward(d)["fp"]).tolist():
            result.setdefault(f, []).append(d)
    return result


def candidates(index, tokens):
    """{doc name: number of the query's distinct fingerprints found in that doc}."""
    fps, _ = W.get_winnowed_fingerprints(" ".join(tokens))
    ids = index.fingerprint_ids(fps)
    found = set(ids[ids >= 0].tolist())
    counts = Counter()
    for f, docs in postings(index).items():
        if f in found:
            counts.update(docs)
    return {index.doc_name(d): n for d, n in counts.items()}


def n_query_fingerprints(tokens):
    fps, _ = W.get_winnowed_fingerprints(" ".join(tokens))
    return len(np.unique(fps))


def check_df_and_heads(index, k):
    """df and heads of every fingerprint against the brute-forced postings."""
    assert index.K == k
    lists = postings(index)
    assert index.num_shared_fingerprints == sum(len(docs) >= 2 for docs in lists.values())
    for f in range(index.num_fingerprints):
        docs = lists[f]
        assert index.df[f] == len(docs), f
        assert index.heads(f).tolist() == docs[:k], f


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


def test_small_index_shape(small):
    assert small.num_documents == len(SMALL_DOCS)
    assert small.get_metadata() == W.to_metadata()
    assert sorted(small.doc_name(d) for d in range(small.num_documents)) == sorted(n for n, _ in SMALL_DOCS)
    assert small.doc_name(small.doc_id("dokument-ø")) == "dokument-ø"
    assert small.num_entries == sum(len(small.forward(d)) for d in range(small.num_documents))
    assert small.num_entries == sum(len(W.get_winnowed_fingerprints(" ".join(t))[0]) for _, t in SMALL_DOCS)


def test_shared_passage_is_found_in_every_copy(small):
    counts = candidates(small, PASSAGE)
    n = n_query_fingerprints(PASSAGE)
    assert n > 0
    assert set(counts) == set(PASSAGE_OFFSETS), counts
    # Every window of the query is also a window of each copy, over the same
    # k-grams, so every query fingerprint is selected in every copy.
    for name in PASSAGE_OFFSETS:
        assert counts[name] == n, (name, counts[name], n)


def test_passage_hits_are_at_the_right_positions(small):
    fps, _ = W.get_winnowed_fingerprints(" ".join(PASSAGE))
    query_ids = set(small.fingerprint_ids(fps).tolist()) - {-1}
    for name, offset in PASSAGE_OFFSETS.items():
        entries = small.forward(small.doc_id(name))
        hits = entries[np.isin(entries["fp"], list(query_ids))]
        assert len(hits) > 0
        positions = hits["position"].tolist()
        # Positions are character offsets; a k-gram at token p covers tokens p .. p + LENGTH - 1.
        assert min(positions) >= offset * CHARS_PER_TOKEN
        assert max(positions) <= (offset + len(PASSAGE) - LENGTH) * CHARS_PER_TOKEN


def test_unshared_part_of_a_document_is_found_only_in_its_copies(small):
    orig = dict(SMALL_DOCS)["orig"]
    for part in (orig[:60], orig[100:]):  # before and after the passage
        counts = candidates(small, part)
        assert set(counts) == {"orig", "twin"}
        assert counts["orig"] == counts["twin"] == n_query_fingerprints(part)


def test_reuse_between_two_documents(small):
    pair_a = dict(SMALL_DOCS)["pair-a"]
    shared = pair_a[100:130]
    counts = candidates(small, shared)
    assert counts == {"pair-a": n_query_fingerprints(shared), "pair-b": n_query_fingerprints(shared)}
    # The rest of pair-a is its own.
    assert set(candidates(small, pair_a[:100])) == {"pair-a"}
    assert set(candidates(small, pair_a[130:])) == {"pair-a"}


def test_whole_document_query_matches_itself_exactly(small):
    docs = dict(SMALL_DOCS)
    for name, tokens in SMALL_DOCS:
        fps, positions = W.get_winnowed_fingerprints(" ".join(tokens))
        ids = small.fingerprint_ids(fps)
        assert np.all(ids >= 0), name
        entries = small.forward(small.doc_id(name))
        assert small.fingerprints[entries["fp"]].tolist() == fps.tolist(), name
        assert entries["position"].tolist() == positions.tolist(), name
        assert np.all(positions % CHARS_PER_TOKEN == 0) and positions[-1] < len(tokens) * CHARS_PER_TOKEN
        counts = candidates(small, tokens)
        assert counts[name] == len(np.unique(fps)), name
        if name in UNRELATED:
            assert set(counts) == {name}, counts
    # The twin and the original are indistinguishable from either of them.
    for name in ("orig", "twin"):
        counts = candidates(small, docs[name])
        assert counts["orig"] == counts["twin"] == n_query_fingerprints(docs[name])


def test_unseen_text_has_no_candidates(small):
    rng = np.random.default_rng(999)
    fresh = pseudo_words(rng, 100)
    fps, _ = W.get_winnowed_fingerprints(" ".join(fresh))
    assert len(fps) > 0
    assert np.all(small.fingerprint_ids(fps) == -1)
    assert candidates(small, fresh) == {}


def test_postings_match_the_reuse_relations(small):
    name_sets = Counter()
    for f, docs in postings(small).items():
        names = frozenset(small.doc_name(d) for d in docs)
        name_sets[names] += 1
    passage_set = frozenset(PASSAGE_OFFSETS)
    pair_set = frozenset({"pair-a", "pair-b"})
    assert name_sets[passage_set] > 0  # fingerprints of the shared passage
    assert name_sets[frozenset({"orig", "twin"})] > 0  # the rest of orig
    assert name_sets[pair_set] > 0
    for name in UNRELATED:
        assert name_sets[frozenset({name})] > 0
    # No fingerprint links documents that share no text.  (Fingerprints picked by
    # windows straddling a passage boundary may sit in a subset of the copies.)
    for names in name_sets:
        assert names <= passage_set or names <= pair_set or len(names) == 1, names
        assert ("orig" in names) == ("twin" in names), names


def test_df_and_heads_match_the_reuse_relations(small):
    check_df_and_heads(small, K_SMALL)
    fps, _ = W.get_winnowed_fingerprints(" ".join(PASSAGE))
    passage_ids = set(small.fingerprint_ids(fps).tolist()) - {-1}
    copies = sorted(small.doc_id(name) for name in PASSAGE_OFFSETS)
    for f in passage_ids:  # five copies: the head is truncated to the K smallest ids
        assert small.df[f] == len(PASSAGE_OFFSETS)
        assert small.heads(f).tolist() == copies[:K_SMALL]
    orig = dict(SMALL_DOCS)["orig"]
    fps, _ = W.get_winnowed_fingerprints(" ".join(orig[:60]))
    twins = sorted([small.doc_id("orig"), small.doc_id("twin")])
    for f in set(small.fingerprint_ids(fps).tolist()) - {-1}:  # two copies: padded
        assert small.df[f] == 2
        assert small.heads(f).tolist() == twins
    for name in UNRELATED:
        d = small.doc_id(name)
        for f in np.unique(small.forward(d)["fp"]).tolist():
            assert small.df[f] == 1
            assert small.heads(f).tolist() == [d]


def test_batch_reads_equal_single_reads(small):
    rng = np.random.default_rng(0)
    doc_ids = rng.integers(0, small.num_documents, size=30).tolist()
    for got, d in zip(small.forward_batch(doc_ids), doc_ids):
        assert got.tolist() == small.forward(d).tolist()
    fp_ids = rng.integers(0, small.num_fingerprints, size=200).tolist()
    for heads, f in zip(small.heads_batch(fp_ids), fp_ids):
        assert heads.tolist() == small.heads(f).tolist()


# --------------------------------------------------------------------------- final


@pytest.fixture(scope="module")
def small_final(tmp_path_factory):
    root = tmp_path_factory.mktemp("small_final")
    corpus = write_corpus(root / "corpus.jsonl", SMALL_DOCS)
    # Several shards and fingerprint ranges, merged into a final index.
    index = build_index(corpus, str(root / "index"), LENGTH, WINDOW, n_workers=2, max_memory_gb=1e-6, nb_heads=K_SMALL)
    yield index
    index.close()


def test_final_index_keeps_shared_fingerprints_only(small, small_final):
    assert small_final.min_df == 2
    shared = {int(small.fingerprints[f]) for f, docs in postings(small).items() if len(docs) >= 2}
    assert set(np.asarray(small_final.fingerprints).tolist()) == shared
    df = np.asarray(small_final.df)
    assert np.all(df >= 2) and np.all(np.diff(df) >= 0)
    check_df_and_heads(small_final, K_SMALL)
    assert small_final.num_entries == sum(
        int(np.count_nonzero(np.isin(small.fingerprints[small.forward(d)["fp"]], list(shared))))
        for d in range(small.num_documents)
    )
    for name in UNRELATED:
        assert len(small_final.forward(small_final.doc_id(name))) == 0


def test_final_index_queries(small_final):
    counts = candidates(small_final, PASSAGE)
    assert set(counts) == set(PASSAGE_OFFSETS)
    assert all(n == n_query_fingerprints(PASSAGE) for n in counts.values())
    fps, _ = W.get_winnowed_fingerprints(" ".join(PASSAGE))
    assert np.all(small_final.df[small_final.fingerprint_ids(fps)] == len(PASSAGE_OFFSETS))
    # Singletons are not indexed.
    solo = dict(SMALL_DOCS)["solo-1"]
    fps, _ = W.get_winnowed_fingerprints(" ".join(solo))
    assert np.all(small_final.fingerprint_ids(fps) == -1)
    assert candidates(small_final, solo) == {}


# --------------------------------------------------------------------------- large


N_BIG, TOKENS_PER_DOC = 300, 80


def big_docs():
    rng = np.random.default_rng(2024)
    return [(f"big-{i:04d}", pseudo_words(rng, TOKENS_PER_DOC, vocab=20_000)) for i in range(N_BIG)]


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    root = tmp_path_factory.mktemp("big")
    docs = big_docs()
    corpus = write_corpus(root / "corpus.jsonl", docs)
    # About five shards, merged by two processes into several fingerprint ranges;
    # a partial index, since random documents share nothing (a final one would be empty).
    n_entries = sum(len(W.get_winnowed_fingerprints(" ".join(t))[0]) for _, t in docs)
    per_shard_gb = (n_entries / 5) * ShardBuffer.PEAK_BYTES_PER_ENTRY / 2**30
    index = build_index(
        corpus, str(root / "index"), LENGTH, WINDOW, n_workers=2, max_memory_gb=per_shard_gb, nb_heads=2, compact_index=False
    )
    yield index
    index.close()


def test_big_index_spans_several_fingerprint_blocks(big):
    assert big.num_documents == N_BIG
    assert big.num_fingerprints > 3 * FINGERPRINT_BLOCK
    fps = np.asarray(big.fingerprints)
    assert np.all(fps[1:] > fps[:-1])


def test_big_lookup_of_every_fingerprint(big):
    fps = np.asarray(big.fingerprints)
    n = len(fps)
    assert big.fingerprint_ids(fps).tolist() == list(range(n))
    # Shuffled, with repeats, and across block boundaries.
    rng = np.random.default_rng(1)
    idx = np.concatenate([rng.integers(0, n, size=500), [0, FINGERPRINT_BLOCK - 1, FINGERPRINT_BLOCK, FINGERPRINT_BLOCK + 1, n - 1]])
    assert big.fingerprint_ids(fps[idx]).tolist() == idx.tolist()
    # Values that are not fingerprints, including ones adjacent to real ones.
    extremes = np.array([0, 2**64 - 1], dtype=np.uint64)
    absent = np.setdiff1d(np.concatenate([fps + np.uint64(1), fps - np.uint64(1), extremes]), fps)
    assert len(absent) > 0
    assert np.all(big.fingerprint_ids(absent) == -1)


def test_big_forward_df_and_heads_are_consistent(big):
    for d in range(big.num_documents):
        entries = big.forward(d)
        assert len(entries) > 0
        assert np.all(np.diff(entries["position"].astype(np.int64)) > 0)
    check_df_and_heads(big, 2)
    lists = postings(big)
    assert sum(len(docs) for docs in lists.values()) <= big.num_entries


def test_big_documents_retrieve_themselves(big):
    docs = dict(big_docs())
    rng = np.random.default_rng(7)
    for i in rng.integers(0, N_BIG, size=25):
        name = f"big-{i:04d}"
        counts = candidates(big, docs[name])
        assert counts[name] == n_query_fingerprints(docs[name])
        assert max(counts.values()) == counts[name]
        # A 20-token excerpt is enough to find the document it was taken from.
        excerpt = docs[name][30:50]
        assert candidates(big, excerpt)[name] == n_query_fingerprints(excerpt)


def test_big_batch_reads_equal_single_reads(big):
    ids = np.random.default_rng(3).integers(0, big.num_fingerprints, size=300).tolist()
    assert [h.tolist() for h in big.heads_batch(ids)] == [big.heads(f).tolist() for f in ids]
    docs = list(range(0, N_BIG, 7))
    assert [a.tolist() for a in big.forward_batch(docs)] == [big.forward(d).tolist() for d in docs]


def exact_token_span(tokens_a, tokens_b, offset_a, offset_b, n):
    """Character span, in two token lists, of the ``n`` tokens copied from
    ``offset_a`` to ``offset_b``, extended while the neighbouring tokens agree (the
    exact passage ``utils.exact_bounds`` must find): ``(start_a, end_a, start_b,
    end_b)``, the ends exclusive."""
    lo_a, lo_b = offset_a, offset_b
    while lo_a > 0 and lo_b > 0 and tokens_a[lo_a - 1] == tokens_b[lo_b - 1]:
        lo_a, lo_b = lo_a - 1, lo_b - 1
    hi_a, hi_b = offset_a + n, offset_b + n
    while hi_a < len(tokens_a) and hi_b < len(tokens_b) and tokens_a[hi_a] == tokens_b[hi_b]:
        hi_a, hi_b = hi_a + 1, hi_b + 1
    c_ = CHARS_PER_TOKEN
    return lo_a * c_, hi_a * c_ - 1, lo_b * c_, hi_b * c_ - 1
