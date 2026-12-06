"""Retrieval tests on indexes built from synthetic corpora with known text reuse.

The small corpus has ten documents of pseudo-words with a controlled amount of
copying between them (a passage shared by several documents, a full duplicate, a
reuse between two otherwise unrelated documents).  A query text is resolved the
way a detector would: winnow it, look its fingerprints up, and walk the inverse
lists.  The large corpus is random and only there to span many fingerprint blocks
of the two-level lookup and several shards and merge ranges.
"""

import json
from collections import Counter

import numpy as np
import pytest

from deja_lu import winnower
from deja_lu.index_builder import ShardBuffer, build_index
from deja_lu.indexes import FINGERPRINT_BLOCK, DiskBasedDoubleIndex

LENGTH, WINDOW = 4, 6
W = winnower.Winnower(length=LENGTH, window_size=WINDOW)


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
PASSAGE_OFFSETS = {"orig": 60, "twin": 60, "quote-a": 20, "quote-b": 90, "quote-c": 0}
UNRELATED = {"solo-1", "solo-2", "dokument-ø"}


def write_corpus(path, docs):
    with open(path, "w", encoding="utf-8") as f:
        for name, tokens in docs:
            f.write(json.dumps({"id": name, "text": " ".join(tokens)}, ensure_ascii=False) + "\n")
    return str(path)


def candidates(index, tokens):
    """{doc name: number of the query's distinct fingerprints found in that doc}."""
    fps, _ = W.get_winnowed_fingerprints(" ".join(tokens))
    ids = index.fingerprint_ids(fps)
    found = np.unique(ids[ids >= 0])
    counts = Counter()
    for docs in index.inverse_batch(found):
        counts.update(docs.tolist())
    return {index.doc_name(d): n for d, n in counts.items()}


def n_query_fingerprints(tokens):
    fps, _ = W.get_winnowed_fingerprints(" ".join(tokens))
    return len(np.unique(fps))


@pytest.fixture(scope="module")
def small_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("small")
    corpus = write_corpus(root / "corpus.jsonl", SMALL_DOCS)
    build_index(corpus, str(root / "index"), LENGTH, WINDOW, n_workers=1).close()
    return str(root / "index")


@pytest.fixture(params=[1, 2], ids=["serial", "threads"])
def small(small_dir, request):
    index = DiskBasedDoubleIndex(small_dir, n_workers=request.param)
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
        # A k-gram at position p covers tokens p .. p + LENGTH - 1.
        assert min(positions) >= offset
        assert max(positions) <= offset + len(PASSAGE) - LENGTH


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


def test_inverse_lists_match_the_reuse_relations(small):
    name_sets = Counter()
    for f in range(small.num_fingerprints):
        names = frozenset(small.doc_name(int(d)) for d in small.inverse(f))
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


def test_batch_reads_equal_single_reads(small):
    rng = np.random.default_rng(0)
    doc_ids = rng.integers(0, small.num_documents, size=30).tolist()
    for got, d in zip(small.forward_batch(doc_ids), doc_ids):
        assert got.tolist() == small.forward(d).tolist()
    fp_ids = rng.integers(0, small.num_fingerprints, size=200).tolist()
    for got, f in zip(small.inverse_batch(fp_ids), fp_ids):
        assert got.tolist() == small.inverse(f).tolist()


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
    # About five shards, merged by two processes into several fingerprint ranges.
    n_entries = sum(len(W.get_winnowed_fingerprints(" ".join(t))[0]) for _, t in docs)
    per_shard_gb = (n_entries / 5) * ShardBuffer.PEAK_BYTES_PER_ENTRY / 2**30
    index = build_index(corpus, str(root / "index"), LENGTH, WINDOW, n_workers=2, max_memory_gb=per_shard_gb)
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


def test_big_forward_and_inverse_are_consistent(big):
    seen = np.zeros(big.num_fingerprints, dtype=np.int64)
    for d in range(big.num_documents):
        entries = big.forward(d)
        assert len(entries) > 0
        assert np.all(np.diff(entries["position"].astype(np.int64)) > 0)
        fp_ids = np.unique(entries["fp"])
        seen[fp_ids] += 1
        for f, docs in zip(fp_ids.tolist(), big.inverse_batch(fp_ids)):
            assert d in docs.tolist(), (d, f)
    lengths = np.array([len(big.inverse(f)) for f in range(big.num_fingerprints)])
    assert lengths.tolist() == seen.tolist()
    assert lengths.sum() <= big.num_entries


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


def test_big_index_reopens_with_threads(big):
    with_threads = DiskBasedDoubleIndex(big.index_dir, n_workers=4)
    try:
        ids = np.random.default_rng(3).integers(0, big.num_fingerprints, size=300).tolist()
        assert [a.tolist() for a in with_threads.inverse_batch(ids)] == [big.inverse(f).tolist() for f in ids]
        docs = list(range(0, N_BIG, 7))
        assert [a.tolist() for a in with_threads.forward_batch(docs)] == [big.forward(d).tolist() for d in docs]
    finally:
        with_threads.close()
