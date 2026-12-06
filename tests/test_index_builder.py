"""End-to-end tests for deja_lu.index_builder on a small corpus."""

import gzip
import json
import os

import numpy as np
import pytest
import zstandard

from deja_lu import index_builder, winnower
from deja_lu.index_builder import Indexer, ShardBuffer, build_index, merge_indexes
from deja_lu.indexes import DiskBasedDoubleIndex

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


def expected_inverse(forward):
    """{hash: sorted list of names} derived from the forward dictionary."""
    result = {}
    for name, entries in forward.items():
        for fp, _ in entries:
            result.setdefault(fp, set()).add(name)
    return {fp: sorted(names) for fp, names in result.items()}


def dump(index):
    """The same two dictionaries, read back from an index."""
    fps = index.fingerprints
    assert len(fps) == 0 or np.all(fps[1:] > fps[:-1]), "fingerprints must be sorted and unique"
    forward = {}
    for d in range(index.num_documents):
        entries = index.forward(d)
        forward[index.doc_name(d)] = list(zip(fps[entries["fp"]].tolist(), entries["position"].tolist()))
    inverse = {}
    for f in range(index.num_fingerprints):
        docs = index.inverse(f)
        assert np.all(docs[1:] > docs[:-1]), "inverse lists must be sorted and distinct"
        inverse[int(fps[f])] = sorted(index.doc_name(int(d)) for d in docs)
    return forward, inverse


def names_by_id(index):
    return [index.doc_name(d) for d in range(index.num_documents)]


def check(index, docs):
    forward = expected_forward(docs)
    got_forward, got_inverse = dump(index)
    assert got_forward == forward
    assert got_inverse == expected_inverse(forward)
    for d in range(index.num_documents):
        assert index.doc_id(index.doc_name(d)) == d


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    docs = DOCS + [("doc-05", DOCS[5][1])]  # a duplicated line, to be skipped
    return write_corpus(tmp_path_factory.mktemp("corpus") / "corpus.jsonl", docs)


def test_build_index(corpus, tmp_path):
    index = build_index(corpus, str(tmp_path / "index"), LENGTH, WINDOW, n_workers=1)
    assert index.num_documents == len(DOCS)
    assert index.get_metadata() == winnower.Winnower(length=LENGTH, window_size=WINDOW).to_metadata()
    check(index, DOCS)
    assert not os.path.exists(tmp_path / "index" / "shards")
    names = names_by_id(index)
    index.close()

    # Doc ids are a pseudo-random permutation of the corpus order, fixed by the seed.
    assert sorted(names) == [name for name, _ in DOCS]
    assert names != [name for name, _ in DOCS]
    with pytest.raises(ValueError):
        build_index(corpus, str(tmp_path / "index"), LENGTH, WINDOW, n_workers=1)
    same = build_index(corpus, str(tmp_path / "index"), LENGTH, WINDOW, n_workers=1, delete_existing=True)
    assert names_by_id(same) == names
    same.close()
    other = build_index(corpus, str(tmp_path / "other"), LENGTH, WINDOW, n_workers=1, seed=1)
    assert names_by_id(other) != names
    other.close()


def test_shards_and_merge(corpus, tmp_path):
    # A tiny memory budget forces a shard every dozen entries or so, and the merge
    # into several fingerprint and doc ranges.
    tiny = 1e-6
    shards = Indexer(LENGTH, WINDOW, n_workers=1, max_memory_gb=tiny).index_file(corpus, str(tmp_path / "shards"))
    assert len(shards) > 2
    shard_names = []
    for shard in shards:
        with_shard = DiskBasedDoubleIndex(shard)  # every shard is a valid index
        shard_names.append(set(names_by_id(with_shard)))
        with_shard.close()

    index = merge_indexes(str(tmp_path / "shards"), str(tmp_path / "merged"), n_workers=2, max_memory_gb=tiny)
    check(index, DOCS)
    assert not os.path.exists(tmp_path / "merged" / "_parts")
    # The inputs are interleaved, not concatenated: shard documents do not all come
    # in shard order.
    ids = {name: d for d, name in enumerate(names_by_id(index))}
    spans = [(min(ids[n] for n in names), max(ids[n] for n in names)) for names in shard_names]
    assert any(hi > spans[k + 1][0] for k, (_, hi) in enumerate(spans[:-1]))
    index.close()


def test_interleave():
    maps = index_builder._interleave([3, 5, 0, 1])
    assert sorted(np.concatenate(maps).tolist()) == list(range(9))
    assert all(np.all(np.diff(m) > 0) for m in maps)
    assert [len(m) for m in maps] == [3, 5, 0, 1]


def test_merge_of_two_halves_equals_whole(tmp_path):
    half = len(DOCS) // 2
    parts = []
    for k, docs in enumerate((DOCS[:half], DOCS[half:])):
        corpus = write_corpus(tmp_path / f"part{k}.jsonl", docs)
        build_index(corpus, str(tmp_path / f"index{k}"), LENGTH, WINDOW, n_workers=1).close()
        parts.append(str(tmp_path / f"index{k}"))

    merged = merge_indexes(parts, str(tmp_path / "merged"), n_workers=1)
    check(merged, DOCS)
    merged.close()

    # Re-merging a merged index with another one works too (the ids are renumbered).
    again = merge_indexes([str(tmp_path / "merged"), parts[0]], str(tmp_path / "again"), n_workers=1)
    assert again.num_documents == len(DOCS) + half
    again.close()


def test_merge_rejects_incompatible_metadata(tmp_path):
    corpus = write_corpus(tmp_path / "c.jsonl", DOCS[:4])
    build_index(corpus, str(tmp_path / "a"), LENGTH, WINDOW, n_workers=1).close()
    build_index(corpus, str(tmp_path / "b"), LENGTH + 1, WINDOW, n_workers=1).close()
    with pytest.raises(ValueError):
        merge_indexes([str(tmp_path / "a"), str(tmp_path / "b")], str(tmp_path / "out"), n_workers=1)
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
        index = build_index(str(tmp_path / f"corpus.jsonl.{suffix}"), str(tmp_path / suffix), LENGTH, WINDOW, n_workers=1)
        check(index, DOCS)
        index.close()


def test_shard_buffer_growth_and_duplicates(tmp_path, monkeypatch):
    # A tiny chunk size forces the buffer to grow several times, once by more than
    # one chunk (document "b" alone does not fit in a chunk).
    monkeypatch.setattr(ShardBuffer, "_CHUNK", 4)
    buffer = ShardBuffer(winnower.Winnower(LENGTH, WINDOW).to_metadata(), np.random.default_rng(0))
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
    assert buffer.doc_count == 4
    assert buffer.size == 10

    buffer.save(str(tmp_path / "shard"))
    index = DiskBasedDoubleIndex(str(tmp_path / "shard"))
    forward, inverse = dump(index)
    expected = {name: list(zip(fps, positions)) for name, (fps, positions) in docs.items()}
    assert forward == expected
    assert inverse == expected_inverse(expected)
    assert index.num_entries == 10
    assert index.num_fingerprints == 8
    index.close()


def test_corpus_without_fingerprints(tmp_path):
    docs = [("short-0", "too short"), ("short-1", "also far too short"), ("short-2", "x")]
    corpus = write_corpus(tmp_path / "short.jsonl", docs)
    index = build_index(corpus, str(tmp_path / "index"), LENGTH, WINDOW, n_workers=1)
    assert index.num_documents == 3
    assert index.num_fingerprints == 0
    assert index.num_entries == 0
    check(index, docs)
    assert all(len(index.forward(d)) == 0 for d in range(3))
    assert index.fingerprint_ids(np.array([1, 2, 3], dtype=np.uint64)).tolist() == [-1, -1, -1]
    index.close()
