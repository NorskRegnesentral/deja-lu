"""End-to-end tests for deja_lu.index_builder on a small corpus."""

import gzip
import json
import os

import numpy as np
import pytest
import zstandard

from deja_lu import index_builder, seekable, utils, winnower
from deja_lu.index_builder import Indexer, ShardBuffer, build_index, finalise_index, merge_indexes
from deja_lu.indexes import MAX_DOC_NAME_BYTES, MAX_POSITION, NO_FILE, ForwardIndex

SENTENCES = [
    "the quick brown fox jumps over the lazy dog near the river bank",
    "a stitch in time saves nine but a watched pot never boils at all",
    "all that glitters is not gold and not all those who wander are lost",
    "to be or not to be that is the question whether tis nobler in the mind",
    "it was the best of times it was the worst of times it was the age of wisdom",
]
DOCS = [
    ("doc-00", SENTENCES[0]),
    ("doc-01", SENTENCES[1] + " " + SENTENCES[2]),
    ("doc-02", SENTENCES[0] + " " + SENTENCES[0]),  # repeats its own fingerprints
    ("doc-03", "too short"),  # yields no fingerprints, but is still a document
    ("doc-04", SENTENCES[3]),
    ("doc-05", SENTENCES[4] + " " + SENTENCES[1]),
    ("doc-06", SENTENCES[2] + " " + SENTENCES[3] + " " + SENTENCES[4]),
    ("doc-07", "unrelated words that share nothing with any other document here at all today"),
    ("doc-08", SENTENCES[1]),
    ("doc-09", SENTENCES[4]),
    ("doc-10", SENTENCES[2]),
    ("doc-11", SENTENCES[0] + " " + SENTENCES[3]),
]
LENGTH, WINDOW = 4, 6


def write_corpus(path, docs):
    with open(path, "w", encoding="utf-8") as f:
        for doc_id, text in docs:
            f.write(json.dumps({"id": doc_id, "text": text}) + "\n")
    return str(path)


def expected_forward(docs):
    """{name: [(hash, position), ...]} straight from the Winnower."""
    w = winnower.Winnower(length=LENGTH, window_size=WINDOW)
    result = {}
    for doc_id, text in docs:
        fps, positions = w.get_winnowed_fingerprints(text)
        result[doc_id] = list(zip(fps.tolist(), positions.tolist()))
    return result


def expected_postings(forward):
    """{hash: sorted list of names} derived from the forward dictionary."""
    result = {}
    for name, entries in forward.items():
        for fp, _ in entries:
            result.setdefault(fp, set()).add(name)
    return {fp: sorted(names) for fp, names in result.items()}


def shared_hashes(docs):
    """The hashes found in at least two of the documents: all a final index keeps."""
    return {fp for fp, names in expected_postings(expected_forward(docs)).items() if len(names) >= 2}


def dump(index):
    """The forward dictionary read back from an index."""
    fps = np.asarray(index.fingerprints)
    assert len(np.unique(fps)) == len(fps), "fingerprints must be unique"
    assert np.all(fps[1:] > fps[:-1]), "fingerprints must be sorted"
    if index.min_df >= 2:
        assert np.all(np.asarray(index.df) >= 2), "a final index holds shared fingerprints only"
    forward = {}
    for d in range(index.num_documents):
        entries = index.forward(d)
        forward[index.doc_name(d)] = list(zip(fps[entries["fp"]].tolist(), entries["position"].tolist()))
    return forward


def names_by_id(index):
    return [index.doc_name(d) for d in range(index.num_documents)]


def check(index, docs):
    """The forward index against the Winnower: every entry of a partial index, the
    entries of shared fingerprints of a final one.  Every document's location reads
    its line back from the corpus."""
    forward = expected_forward(docs)
    if index.min_df >= 2:
        shared = shared_hashes(docs)
        forward = {name: [e for e in entries if e[0] in shared] for name, entries in forward.items()}
    assert dump(index) == forward
    for d in range(index.num_documents):
        assert index.doc_id(index.doc_name(d)) == d
    check_locations(index, docs)


def check_locations(index, docs):
    """Every document's recorded location holds its JSON line, and retrieving the
    documents gives them back."""
    texts = dict(docs)
    for d in range(index.num_documents):
        name = index.doc_name(d)
        path, offset, length = index.doc_location(d)
        assert path in index.corpus_files
        line = utils.read_lines_at(path, [(offset, length)])[0]
        assert json.loads(line) == {"id": name, "text": texts[name]}
        assert not line.endswith(b"\n")
    names = names_by_id(index)[::-1]
    assert index.retrieve_docs(names) == [{"id": n, "text": texts[n]} for n in names]


def check_df_and_heads(index, docs, k, truncated=True):
    """df and heads of every fingerprint against the postings derived from the corpus.

    With ``truncated``, some fingerprint must have df > k (its head is cut to k).
    """
    assert index.K == k
    postings = expected_postings(expected_forward(docs))
    ids = {name: d for d, name in enumerate(names_by_id(index))}
    n_multi = 0
    for f in range(index.num_fingerprints):
        doc_ids = sorted(ids[name] for name in postings[int(index.fingerprints[f])])
        assert index.df[f] == len(doc_ids)
        assert index.heads(f).tolist() == doc_ids[:k]
        n_multi += len(doc_ids) >= 2
    assert index.num_shared_fingerprints == n_multi
    assert n_multi == len(shared_hashes(docs))
    assert index.num_fingerprints == (n_multi if index.min_df >= 2 else len(postings))
    assert any(index.df[f] > k for f in range(index.num_fingerprints)) == truncated
    batch = index.heads_batch(range(index.num_fingerprints))
    assert [h.tolist() for h in batch] == [index.heads(f).tolist() for f in range(index.num_fingerprints)]
    # The hash lookup finds every indexed fingerprint, and no other.
    hashes = np.array(sorted(postings), dtype=np.uint64)
    found = index.fingerprint_ids(hashes)
    assert all(index.fingerprints[i] == h for i, h in zip(found.tolist(), hashes.tolist()) if i >= 0)
    assert {int(h) for h, i in zip(hashes.tolist(), found.tolist()) if i < 0} == (
        set(postings) - shared_hashes(docs) if index.min_df >= 2 else set()
    )


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    docs = DOCS + [("doc-05", DOCS[5][1])]  # a duplicated line, to be skipped
    return write_corpus(tmp_path_factory.mktemp("corpus") / "corpus.jsonl", docs)


def test_build_index(corpus, tmp_path):
    index = build_index(corpus, str(tmp_path / "index"), LENGTH, WINDOW, n_workers=1)
    assert index.min_df == 2  # final by default
    assert index.K == 16
    assert index.num_documents == len(DOCS)
    assert index.get_metadata() == winnower.Winnower(length=LENGTH, window_size=WINDOW).to_metadata()
    check(index, DOCS)
    check_df_and_heads(index, DOCS, 16, truncated=False)
    assert not os.path.exists(tmp_path / "index" / "shards")
    names = names_by_id(index)
    index.close()

    # Doc ids follow the hashes of the names: not the corpus order, and the same
    # whatever the order the documents come in.
    assert sorted(names) == [name for name, _ in DOCS]
    assert names != [name for name, _ in DOCS]
    with pytest.raises(ValueError):
        build_index(corpus, str(tmp_path / "index"), LENGTH, WINDOW, n_workers=1)
    same = build_index(corpus, str(tmp_path / "index"), LENGTH, WINDOW, n_workers=1, delete_existing=True)
    assert names_by_id(same) == names
    reversed_corpus = write_corpus(tmp_path / "reversed.jsonl", DOCS[::-1])
    other = build_index(reversed_corpus, str(tmp_path / "other"), LENGTH, WINDOW, n_workers=1)
    assert names_by_id(other) == names
    assert dump(other) == dump(same)
    same.close()
    other.close()

    # A partial index keeps every fingerprint, with the same df and heads.
    partial = build_index(corpus, str(tmp_path / "partial"), LENGTH, WINDOW, n_workers=1, compact_index=False, nb_heads=2)
    assert partial.min_df == 1
    assert names_by_id(partial) == names
    check(partial, DOCS)
    check_df_and_heads(partial, DOCS, 2)
    partial.close()


def test_shards_and_merge(corpus, tmp_path):
    # A tiny memory budget forces a shard every dozen entries or so, and the merge
    # into several fingerprint and doc ranges.
    tiny = 1e-6
    shards = Indexer(LENGTH, WINDOW, n_workers=1, max_memory_gb=tiny, nb_heads=2).index_file(corpus, str(tmp_path / "shards"))
    assert len(shards) > 2
    shard_names = []
    for shard in shards:
        with_shard = ForwardIndex(shard)  # every shard is a valid partial index
        assert with_shard.min_df == 1 and with_shard.K == 2
        shard_docs = [doc for doc in DOCS if doc[0] in set(names_by_id(with_shard))]
        check(with_shard, shard_docs)
        shard_names.append(set(names_by_id(with_shard)))
        with_shard.close()

    index = merge_indexes(str(tmp_path / "shards"), str(tmp_path / "merged"), n_workers=2, max_memory_gb=tiny, compact_index=False)
    assert index.min_df == 1
    assert index.corpus_files == [corpus]  # the shards' common file, listed once
    check(index, DOCS)
    check_df_and_heads(index, DOCS, 2)
    assert not os.path.exists(tmp_path / "merged" / "_parts")
    assert set(index.fingerprints.tolist()) == set(expected_postings(expected_forward(DOCS)))
    # The inputs are interleaved, not concatenated (ids follow the name hashes):
    # shard documents do not all come in shard order.
    ids = {name: d for d, name in enumerate(names_by_id(index))}
    spans = [(min(ids[n] for n in names), max(ids[n] for n in names)) for names in shard_names]
    assert any(hi > spans[k + 1][0] for k, (_, hi) in enumerate(spans[:-1]))
    merged_names = names_by_id(index)
    # The same documents get the same ids whether built in one go or merged.
    whole = build_index(corpus, str(tmp_path / "whole"), LENGTH, WINDOW, n_workers=1, compact_index=False, nb_heads=2)
    assert names_by_id(whole) == merged_names
    whole.close()
    index.close()

    final = merge_indexes(str(tmp_path / "shards"), str(tmp_path / "final"), n_workers=2, max_memory_gb=tiny)
    assert final.min_df == 2
    assert not os.path.exists(tmp_path / "final" / "partial") and not os.path.exists(tmp_path / "final" / "_parts")
    assert names_by_id(final) == merged_names
    check(final, DOCS)
    check_df_and_heads(final, DOCS, 2)
    final.close()


def test_merge_of_two_halves_equals_whole(tmp_path):
    half = len(DOCS) // 2
    parts = []
    for k, docs in enumerate((DOCS[:half], DOCS[half:])):
        corpus = write_corpus(tmp_path / f"part{k}.jsonl", docs)
        build_index(corpus, str(tmp_path / f"index{k}"), LENGTH, WINDOW, n_workers=1, compact_index=False, nb_heads=2).close()
        parts.append(str(tmp_path / f"index{k}"))

    merged = merge_indexes(parts, str(tmp_path / "merged"), n_workers=1)
    assert merged.min_df == 2
    assert merged.corpus_files == [str(tmp_path / "part0.jsonl"), str(tmp_path / "part1.jsonl")]
    check(merged, DOCS)
    check_df_and_heads(merged, DOCS, 2)
    merged.close()

    # A partial merge can be merged again (the ids are renumbered); a final one cannot.
    partial = merge_indexes(parts, str(tmp_path / "partial"), n_workers=1, compact_index=False)
    check(partial, DOCS)
    check_df_and_heads(partial, DOCS, 2)
    partial.close()
    again = merge_indexes([str(tmp_path / "partial"), parts[0]], str(tmp_path / "again"), n_workers=1)
    assert again.num_documents == len(DOCS) + half
    assert again.corpus_files == [str(tmp_path / "part0.jsonl"), str(tmp_path / "part1.jsonl")]
    # The repeated documents are listed twice, each with its (same) location.
    assert again.retrieve_docs([DOCS[0][0]]) == [{"id": DOCS[0][0], "text": DOCS[0][1]}]
    again.close()
    with pytest.raises(ValueError, match="cannot be merged"):
        merge_indexes([str(tmp_path / "merged"), parts[0]], str(tmp_path / "bad"), n_workers=1)


def test_singletons_shared_across_inputs_survive(tmp_path):
    # SENTENCES[0] is in doc-00 (input A) and doc-11 (input B) only: its fingerprints
    # are singletons of each input, yet shared in the merged corpus.  SENTENCES[1]
    # is in doc-01 only: a singleton of the corpus, dropped by the final merge.
    a = [DOCS[0], DOCS[1], DOCS[3]]
    b = [DOCS[4], DOCS[7], DOCS[11]]
    postings = expected_postings(expected_forward(a + b))
    names_a, names_b = {n for n, _ in a}, {n for n, _ in b}
    across = [fp for fp, names in postings.items() if len(names) == 2 and set(names) & names_a and set(names) & names_b]
    assert across, "the split must leave shared fingerprints singleton in each input"
    parts = []
    for k, docs in enumerate((a, b)):
        corpus = write_corpus(tmp_path / f"part{k}.jsonl", docs)
        build_index(corpus, str(tmp_path / f"index{k}"), LENGTH, WINDOW, n_workers=1, compact_index=False).close()
        parts.append(str(tmp_path / f"index{k}"))
    merged = merge_indexes(parts, str(tmp_path / "merged"), n_workers=2, max_memory_gb=1e-6)
    check(merged, a + b)
    check_df_and_heads(merged, a + b, 16, truncated=False)
    assert np.all(merged.fingerprint_ids(np.array(across, dtype=np.uint64)) >= 0)
    assert merged.num_fingerprints < len(postings)
    merged.close()


def test_merge_rejects_incompatible_inputs(tmp_path):
    corpus = write_corpus(tmp_path / "c.jsonl", DOCS[:4])
    build_index(corpus, str(tmp_path / "a"), LENGTH, WINDOW, n_workers=1, compact_index=False).close()
    build_index(corpus, str(tmp_path / "b"), LENGTH + 1, WINDOW, n_workers=1, compact_index=False).close()
    build_index(corpus, str(tmp_path / "k"), LENGTH, WINDOW, n_workers=1, compact_index=False, nb_heads=3).close()
    with pytest.raises(ValueError):
        merge_indexes([str(tmp_path / "a"), str(tmp_path / "b")], str(tmp_path / "out"), n_workers=1)
    with pytest.raises(ValueError, match="Head length"):
        merge_indexes([str(tmp_path / "a"), str(tmp_path / "k")], str(tmp_path / "out"), n_workers=1)
    with pytest.raises(ValueError):
        index_builder._find_indexes(str(tmp_path / "nothing-here"))


def test_parallel_build_matches_serial(corpus, tmp_path):
    # Fingerprints computed in spawned worker processes (and pickled back) must
    # give the very same index as computing them in the parent.
    serial = build_index(corpus, str(tmp_path / "serial"), LENGTH, WINDOW, n_workers=1)
    parallel = build_index(corpus, str(tmp_path / "parallel"), LENGTH, WINDOW, n_workers=3)
    assert names_by_id(parallel) == names_by_id(serial)
    assert dump(parallel) == dump(serial)
    check(parallel, DOCS)
    serial.close()
    parallel.close()


def test_stop_after_and_length_filters(corpus, tmp_path):
    first = build_index(corpus, str(tmp_path / "first"), LENGTH, WINDOW, n_workers=1, stop_after=3)
    assert sorted(names_by_id(first)) == ["doc-00", "doc-01", "doc-02"]
    check(first, DOCS[:3])
    first.close()

    long_enough = [(n, t) for n, t in DOCS if len(t) >= 10]
    assert len(long_enough) == len(DOCS) - 1  # only "too short" goes
    index = build_index(corpus, str(tmp_path / "min"), LENGTH, WINDOW, n_workers=1, min_length=10)
    assert sorted(names_by_id(index)) == [n for n, _ in long_enough]
    check(index, long_enough)
    index.close()

    short_enough = [(n, t) for n, t in DOCS if len(t) <= 70]
    assert 0 < len(short_enough) < len(DOCS)
    index = build_index(corpus, str(tmp_path / "max"), LENGTH, WINDOW, n_workers=1, max_length=70)
    assert sorted(names_by_id(index)) == [n for n, _ in short_enough]
    check(index, short_enough)
    index.close()

    with pytest.raises(ValueError):
        build_index(corpus, str(tmp_path / "none"), LENGTH, WINDOW, n_workers=1, max_length=1)


def test_compressed_corpus_files(tmp_path):
    lines = "".join(json.dumps({"id": n, "text": t}) + "\n" for n, t in DOCS)
    with gzip.open(tmp_path / "corpus.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(lines)
    with open(tmp_path / "corpus.jsonl.zst", "wb") as f, zstandard.ZstdCompressor().stream_writer(f) as w:
        w.write(lines.encode("utf-8"))

    for suffix in ("gz", "zst"):
        corpus = str(tmp_path / f"corpus.jsonl.{suffix}")
        # A plain compressed stream is refused: its documents could not be read back.
        with pytest.raises(ValueError, match="python -m deja_lu.seekable"):
            build_index(corpus, str(tmp_path / suffix), LENGTH, WINDOW, n_workers=1)
        assert seekable.make_seekable(corpus, block_size=100, n_workers=1)  # several blocks, lines across them
        index = build_index(corpus, str(tmp_path / suffix), LENGTH, WINDOW, n_workers=1)
        check(index, DOCS)
        with seekable.SeekableReader(corpus) as reader:
            assert reader.n_blocks > 2
        assert index.retrieve_doc(DOCS[-1][0]) == {"id": DOCS[-1][0], "text": DOCS[-1][1]}
        index.close()


def test_shard_buffer_growth_and_duplicates(tmp_path, monkeypatch):
    # A tiny chunk size forces the buffer to grow several times, once by more than
    # one chunk (document "b" alone does not fit in a chunk).
    monkeypatch.setattr(ShardBuffer, "_CHUNK", 4)
    buffer = ShardBuffer(winnower.Winnower(LENGTH, WINDOW).to_metadata(), k=1)
    docs = {
        "a": ([11, 22, 11], [0, 1, 2]),  # a fingerprint repeated within a document
        "b": ([33, 44, 55, 66, 77], [2, 5, 6, 9, 13]),
        "c": ([], []),  # a document without fingerprints
        "d": ([22, 88], [0, 4]),
    }
    for name, (fps, positions) in docs.items():
        assert buffer.add_fingerprints(name, np.array(fps, dtype=np.uint64), np.array(positions, dtype=np.int32))
        assert len(buffer.entries) >= buffer.size
    assert not buffer.add_fingerprints("a", np.array([99], dtype=np.uint64), np.array([0], dtype=np.int32))
    with pytest.raises(ValueError, match="exceeds"):
        buffer.add_fingerprints("x" * (MAX_DOC_NAME_BYTES + 1), np.array([99], dtype=np.uint64), np.array([0], dtype=np.int32))
    assert buffer.doc_count == 4
    assert buffer.size == 10

    buffer.save(str(tmp_path / "shard"))
    index = ForwardIndex(str(tmp_path / "shard"))
    expected = {name: list(zip(fps, positions)) for name, (fps, positions) in docs.items()}
    assert dump(index) == expected
    assert index.num_entries == 10
    assert index.num_fingerprints == 8
    # 11 twice in "a" counts once; 22 is in "a" and "d", and k=1 keeps the smaller id.
    assert index.df.tolist() == [1, 2, 1, 1, 1, 1, 1, 1]
    a, d = index.doc_id("a"), index.doc_id("d")
    assert index.heads(0).tolist() == [a]
    assert index.heads(1).tolist() == [min(a, d)]
    # Without a corpus file, no location is recorded.
    assert index.corpus_files == [] and index.doc_location(a) is None
    index.close()
    with pytest.raises(ValueError, match="corpus_file"):
        buffer.add_fingerprints("e", np.array([1], dtype=np.uint64), np.array([0], dtype=np.int32), location=(0, 10))


def test_shard_buffer_locations(tmp_path, monkeypatch):
    # A tiny document chunk makes the location array grow; a document may also
    # come without a location, which is then unknown.
    monkeypatch.setattr(ShardBuffer, "_DOC_CHUNK", 2)
    buffer = ShardBuffer(winnower.Winnower(LENGTH, WINDOW).to_metadata(), k=1, corpus_file="corpus.jsonl.zst")
    fps, positions = np.array([11], dtype=np.uint64), np.array([0], dtype=np.int32)
    for k, name in enumerate(["a", "b", "c", "d", "e"]):
        assert buffer.add_fingerprints(name, fps, positions, location=None if name == "c" else (100 * k, 10 + k))
    buffer.save(str(tmp_path / "shard"))
    with ForwardIndex(str(tmp_path / "shard")) as index:
        assert index.corpus_files == ["corpus.jsonl.zst"]
        for k, name in enumerate(["a", "b", "c", "d", "e"]):
            d = index.doc_id(name)
            assert index.doc_location(d) == (None if name == "c" else ("corpus.jsonl.zst", 100 * k, 10 + k))
        assert index.doc_locations([index.doc_id("c")])["file"].tolist() == [NO_FILE]


def test_corpus_without_fingerprints(tmp_path):
    docs = [("short-0", "too short"), ("short-1", "far too short"), ("short-2", "x")]  # fewer than LENGTH tokens: no k-gram
    corpus = write_corpus(tmp_path / "short.jsonl", docs)
    for compact in (False, True):
        index = build_index(corpus, str(tmp_path / f"index{compact}"), LENGTH, WINDOW, n_workers=1, nb_heads=2, compact_index=compact)
        assert index.num_documents == 3
        assert index.num_fingerprints == 0
        assert index.num_entries == 0
        assert index.num_shared_fingerprints == 0
        check(index, docs)
        assert all(len(index.forward(d)) == 0 for d in range(3))
        assert index.fingerprint_ids(np.array([1, 2, 3], dtype=np.uint64)).tolist() == [-1, -1, -1]
        assert index.heads_batch([]) == []
        index.close()


def test_final_index_without_shared_fingerprints(tmp_path):
    docs = [DOCS[1], DOCS[7]]  # nothing in common
    assert not shared_hashes(docs)
    corpus = write_corpus(tmp_path / "c.jsonl", docs)
    index = build_index(corpus, str(tmp_path / "index"), LENGTH, WINDOW, n_workers=1)
    assert index.min_df == 2 and index.num_fingerprints == 0 and index.num_entries == 0
    assert index.num_documents == 2
    check(index, docs)
    index.close()


def test_finalise_index_equals_a_final_build(corpus, tmp_path):
    partial = build_index(corpus, str(tmp_path / "partial"), LENGTH, WINDOW, n_workers=1, compact_index=False, nb_heads=2)
    assert partial.min_df == 1
    partial.close()
    # Several id chunks and doc ranges.
    final = finalise_index(str(tmp_path / "partial"), str(tmp_path / "final"), n_workers=2, max_memory_gb=1e-6)
    assert final.min_df == 2
    check(final, DOCS)
    check_df_and_heads(final, DOCS, 2)
    assert not os.path.exists(tmp_path / "final" / "_parts")
    built = build_index(corpus, str(tmp_path / "built"), LENGTH, WINDOW, n_workers=1, nb_heads=2)
    assert names_by_id(final) == names_by_id(built)
    assert dump(final) == dump(built)
    assert final.df.tolist() == built.df.tolist()
    built.close()
    with pytest.raises(ValueError, match="already is a final index"):
        finalise_index(str(tmp_path / "final"), str(tmp_path / "again"), n_workers=1)
    with pytest.raises(ValueError):  # the output exists
        finalise_index(str(tmp_path / "partial"), str(tmp_path / "final"), n_workers=1)
    final.close()


def test_finalise_without_fingerprint_hashes(corpus, tmp_path):
    build_index(corpus, str(tmp_path / "partial"), LENGTH, WINDOW, n_workers=1, compact_index=False, nb_heads=2).close()
    with_hashes = finalise_index(str(tmp_path / "partial"), str(tmp_path / "final"), n_workers=2, max_memory_gb=1e-6)
    without = finalise_index(
        str(tmp_path / "partial"), str(tmp_path / "bare"), n_workers=2, max_memory_gb=1e-6, fingerprint_hashes=False
    )
    assert without.min_df == 2 and not without.has_fingerprint_hashes
    assert not os.path.exists(tmp_path / "bare" / "fingerprints.npy")
    assert not os.path.exists(tmp_path / "bare" / "fingerprint_blocks.npy")
    # The ids, and everything addressed by them, are those of the index with hashes.
    assert without.num_fingerprints == with_hashes.num_fingerprints
    assert without.df.tolist() == with_hashes.df.tolist()
    assert names_by_id(without) == names_by_id(with_hashes)
    for d in range(without.num_documents):
        assert without.forward(d).tolist() == with_hashes.forward(d).tolist()
    for f in range(without.num_fingerprints):
        assert without.heads(f).tolist() == with_hashes.heads(f).tolist()
    # The same option through the one-step builders.
    built = build_index(corpus, str(tmp_path / "built"), LENGTH, WINDOW, n_workers=1, nb_heads=2, fingerprint_hashes=False)
    assert not built.has_fingerprint_hashes and built.df.tolist() == with_hashes.df.tolist()
    mergeable = build_index(
        corpus, str(tmp_path / "partial2"), LENGTH, WINDOW, n_workers=1, compact_index=False, fingerprint_hashes=False
    )
    assert mergeable.has_fingerprint_hashes  # ignored when every fingerprint is kept
    for index in (with_hashes, without, built, mergeable):
        index.close()


def test_documents_longer_than_the_position_limit_are_truncated(tmp_path, capsys):
    buffer = ShardBuffer(winnower.Winnower(LENGTH, WINDOW).to_metadata(), k=2)
    fps = np.array([11, 22, 33, 44], dtype=np.uint64)
    positions = np.array([0, MAX_POSITION - 1, MAX_POSITION, MAX_POSITION + 1], dtype=np.int32)
    assert buffer.add_fingerprints("long", fps, positions)
    assert buffer.add_fingerprints("short", fps[:1], positions[:1])
    assert "longer than" in capsys.readouterr().out
    assert buffer.size == 4
    buffer.save(str(tmp_path / "shard"))
    index = ForwardIndex(str(tmp_path / "shard"))
    long_entries = index.forward(index.doc_id("long"))
    assert long_entries["position"].tolist() == [0, MAX_POSITION - 1, MAX_POSITION]
    assert index.fingerprints[long_entries["fp"]].tolist() == [11, 22, 33]
    assert index.num_fingerprints == 3  # 44 was dropped with its position
    index.close()
