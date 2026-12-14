"""Tests of deja_lu.utils helpers that stand on their own."""

import gzip
import json
import os
import shutil
import subprocess

import pytest
import zstandard

from deja_lu import seekable, utils

TINY_BLOCK = 64  # bytes per block of the seekable test files: lines straddle blocks


def compress_plain(data, compress):
    """``data`` as one compressed stream (not seekable), or as is."""
    if compress == "zst":
        return zstandard.ZstdCompressor().compress(data)
    if compress == "gz":
        return gzip.compress(data)
    return data


def write(path, docs, compress=None, in_blocks=True):
    """Write the documents as a .jsonl file, plain or compressed (``compress`` in
    "zst", "gz"), in the seekable layout with tiny blocks unless ``in_blocks`` is False."""
    data = "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs).encode("utf-8")
    if compress and in_blocks:
        seekable.write_seekable(str(path), seekable.iter_blocks(data, TINY_BLOCK))
    else:
        path.write_bytes(compress_plain(data, compress))
    return str(path)


def test_collect_texts_streams_the_corpus_files_once(tmp_path):
    first = write(tmp_path / "a.jsonl.zst", [{"id": "d1", "text": "first text"}, {"id": "d2", "text": "second ø"}], "zst")
    second = write(tmp_path / "b.jsonl.gz", [{"id": "d3", "text": "third"}, {"id": "d1", "text": "a repeat, ignored"}], "gz")
    third = write(tmp_path / "c.jsonl", [{"id": "d4", "text": "fourth", "other": "d2"}])
    assert utils.collect_texts(["d1", "d2"], [first, second, third]) == {"d1": "first text", "d2": "second ø"}
    assert utils.collect_texts(["d4", "d3"], [first, second, third]) == {"d3": "third", "d4": "fourth"}
    assert utils.collect_texts(["missing"], [first, second, third]) == {}
    assert utils.collect_texts([], [first]) == {}
    # An id appearing in another field (or as a substring) does not count: the "id" field decides.
    assert utils.collect_texts(["d2"], [third]) == {}
    assert utils.collect_texts(["d"], [first, third]) == {}


def test_parse_overrides():
    assert utils.parse_overrides([]) == {}
    assert utils.parse_overrides(["fresh", "min_votes=3", "seeds=all", "p=0.7", "flag=True", "path=/a/b"]) == {
        "fresh": True, "min_votes": 3, "seeds": "all", "p": 0.7, "flag": True, "path": "/a/b",
    }


def test_avg_chars_per_word_counts_spaces_and_punctuation():
    assert utils.avg_chars_per_word(["ab cd.", "l'eau"]) == pytest.approx(11 / 3)
    with pytest.raises(ValueError):
        utils.avg_chars_per_word(["", "... !"])


@pytest.mark.parametrize("layout", ["plain", "gz", "zst", "gz-seekable", "zst-seekable"])
def test_line_locations_read_back_the_lines(tmp_path, layout):
    compress, in_blocks = (layout.split("-") + [""])[:2]
    compress = None if compress == "plain" else compress
    docs = [
        {"id": "d1", "text": "first text, long enough"},
        {"id": "d2", "text": "ø"},  # too short for min_length: skipped, but its bytes still count
        {"id": "d1", "text": "a repeat, skipped as well"},
        {"id": "d3", "text": "third document with æøå"},
    ]
    path = tmp_path / f"c.jsonl{'.' + compress if compress else ''}"
    raw = "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs[:2]) + "\n" + "".join(
        json.dumps(d, ensure_ascii=False) + "\n" for d in docs[2:]
    )
    data = raw.encode("utf-8")
    if in_blocks:
        seekable.write_seekable(str(path), seekable.iter_blocks(data, TINY_BLOCK))
    else:
        path.write_bytes(compress_plain(data, compress))

    read = list(utils.stream_jsonl(str(path), min_length=5, with_locations=True))
    assert [d["id"] for d in read] == ["d1", "d3"]
    locations = [d.pop(utils.LOCATION_KEY) for d in read]
    assert read == [docs[0], docs[3]]
    assert all(isinstance(v, int) for loc in locations for v in loc)
    expected_lines = [json.dumps(d, ensure_ascii=False).encode("utf-8") for d in (docs[0], docs[3])]
    assert [data[o : o + n] for o, n in locations] == expected_lines
    assert locations[0][0] == 0 and locations[1][0] > locations[0][0] + locations[0][1]
    # Without locations, the documents carry no extra key.
    assert utils.LOCATION_KEY not in next(utils.stream_jsonl(str(path)))

    # Read back in any order, and twice the same line.
    assert utils.read_lines_at(str(path), [locations[1], locations[0], locations[1]]) == expected_lines[::-1] + expected_lines[1:]
    assert utils.read_lines_at(str(path), []) == []
    with pytest.raises(ValueError, match="ends before"):
        utils.read_lines_at(str(path), [(len(data) - 2, 10)])


# ------------------------------------------------------------- seekable files


def sample_data(n_lines=200, seed=0):
    """JSONL bytes of varied line lengths, several TINY_BLOCKs long."""
    import random

    rng = random.Random(seed)
    lines = [json.dumps({"id": f"d{i}", "text": "x" * rng.randint(0, 150) + "æ"}) + "\n" for i in range(n_lines)]
    return "".join(lines).encode("utf-8")


@pytest.mark.parametrize("kind", ["zst", "gz"])
def test_seekable_file_round_trip(tmp_path, kind):
    data = sample_data()
    path = tmp_path / f"c.jsonl.{kind}"
    seekable.write_seekable(str(path), seekable.iter_blocks(data, TINY_BLOCK), n_workers=2)
    assert seekable.seekable_format(str(path)) == kind
    assert seekable.compression_kind(str(path)) == kind

    with seekable.SeekableReader(str(path)) as reader:
        assert reader.size == len(data)
        assert reader.n_blocks == -(-len(data) // TINY_BLOCK)
        assert reader.read() == data
        assert reader.blocks_decoded == reader.n_blocks
        # Random reads, including ones spanning blocks and reaching past the end.
        for start, n in [(0, 1), (TINY_BLOCK - 3, 7), (5 * TINY_BLOCK + 1, 3 * TINY_BLOCK), (len(data) - 2, 10), (len(data) + 5, 3)]:
            assert reader.seek(start) == start
            assert reader.read(n) == data[start : start + n]
            assert reader.tell() == min(start + n, max(start, len(data)))
        # A read inside one block decodes that block only.
        reader.seek(2 * TINY_BLOCK + 10)
        before = reader.blocks_decoded
        reader.read(5)
        assert reader.blocks_decoded == before + 1
        assert reader.seek(-4, os.SEEK_END) == len(data) - 4 and reader.read() == data[-4:]
        with pytest.raises(ValueError):
            reader.seek(-1)

    # Line iteration and the ordinary decoders read it like any compressed file.
    assert b"".join(utils.stream_lines(str(path))) == data
    assert list(utils.stream_lines(str(path))) == data.splitlines(keepends=True)
    with seekable.open_forward(str(path)) as f:
        assert f.read() == data
    if kind == "gz":
        with gzip.open(path, "rb") as f:
            assert f.read() == data
    tool = shutil.which("zstd") if kind == "zst" else shutil.which("gzip")
    if tool:
        assert subprocess.run([tool, "-dc", str(path)], capture_output=True, check=True).stdout == data

    # Empty and single-block files.
    empty = tmp_path / f"empty.jsonl.{kind}"
    seekable.write_seekable(str(empty), [])
    assert seekable.seekable_format(str(empty)) == kind
    with seekable.SeekableReader(str(empty)) as reader:
        assert reader.size == 0 and reader.read() == b""
    one = tmp_path / f"one.jsonl.{kind}"
    seekable.write_seekable(str(one), [b"", data[:10], b""])
    with seekable.SeekableReader(str(one)) as reader:
        assert reader.n_blocks == 1 and reader.read() == data[:10]


def test_seekable_format_detection(tmp_path):
    data = sample_data(20)
    plain = tmp_path / "a.jsonl"
    plain.write_bytes(data)
    assert seekable.seekable_format(str(plain)) == "plain"
    for kind in ("zst", "gz"):
        path = tmp_path / f"a.jsonl.{kind}"
        path.write_bytes(compress_plain(data, kind))
        assert seekable.seekable_format(str(path)) is None
        with pytest.raises(ValueError, match="not a seekable"):
            seekable.SeekableReader(str(path))
        assert b"".join(utils.stream_lines(str(path))) == data  # still readable, forwards
    (tmp_path / "short.zst").write_bytes(b"\x00")
    assert seekable.seekable_format(str(tmp_path / "short.zst")) is None
    with pytest.raises(ValueError, match=".zst or .gz"):
        seekable.write_seekable(str(plain), [data])


@pytest.mark.parametrize("kind", ["zst", "gz"])
def test_make_seekable_in_place(tmp_path, kind):
    data = sample_data()
    path = tmp_path / f"c.jsonl.{kind}"
    path.write_bytes(compress_plain(data, kind))
    assert seekable.seekable_format(str(path)) is None
    assert seekable.make_seekable(str(path), block_size=TINY_BLOCK * 3, n_workers=2)
    assert seekable.seekable_format(str(path)) == kind
    assert os.listdir(tmp_path) == [path.name]  # no temporary file left
    with seekable.SeekableReader(str(path)) as reader:
        assert reader.read() == data
        assert reader.n_blocks == -(-len(data) // (TINY_BLOCK * 3))
    # Rerunning does nothing; neither does a plain file.
    assert not seekable.make_seekable(str(path))
    plain = tmp_path / "p.jsonl"
    plain.write_bytes(data)
    assert not seekable.make_seekable(str(plain))
    assert plain.read_bytes() == data
    # Forced, a seekable file is re-blocked (read through the block reader), same contents.
    assert seekable.make_seekable(str(path), block_size=TINY_BLOCK, n_workers=1, force=True)
    with seekable.SeekableReader(str(path)) as reader:
        assert reader.read() == data
        assert reader.n_blocks == -(-len(data) // TINY_BLOCK)
    assert not seekable.make_seekable(str(plain), force=True)
    # Into another file, leaving the original alone.
    original = tmp_path / f"o.jsonl.{kind}"
    original.write_bytes(compress_plain(data, kind))
    assert seekable.make_seekable(str(original), str(tmp_path / f"s.jsonl.{kind}"), block_size=TINY_BLOCK)
    assert seekable.seekable_format(str(original)) is None
    assert seekable.seekable_format(str(tmp_path / f"s.jsonl.{kind}")) == kind
    with pytest.raises(ValueError, match="block_size"):
        seekable.make_seekable(str(original), block_size=0)


def test_make_seekable_keeps_the_original_when_the_copy_differs(tmp_path, monkeypatch):
    data = sample_data(50)
    path = tmp_path / "c.jsonl.zst"
    compressed = compress_plain(data, "zst")
    path.write_bytes(compressed)
    real = seekable.write_seekable

    def corrupt(file_path, chunks, *args, **kwargs):
        return real(file_path, [c[:-1] + b"?" for c in chunks], *args, **kwargs)

    monkeypatch.setattr(seekable, "write_seekable", corrupt)
    with pytest.raises(RuntimeError, match="does not decompress"):
        seekable.make_seekable(str(path), block_size=TINY_BLOCK, n_workers=1)
    assert path.read_bytes() == compressed
    assert os.listdir(tmp_path) == [path.name]


# ------------------------------------------------------------- exact bounds

SHARED = "the quick brown fox jumps over the lazy dog"


def anchors(text, shared=SHARED):
    """``(start, end)`` of a chain whose first matched k-gram starts at "brown" and
    whose last starts at "lazy", in ``text`` which contains ``shared``."""
    s = text.index(shared)
    return s + shared.index("brown"), s + shared.index("lazy") + 1


def test_exact_bounds_extend_the_recorded_span_to_the_shared_passage():
    text1 = "Intro words here. " + SHARED + " and then more."
    text2 = "Different beginning: " + SHARED + ", unrelated ending!"
    (s1, e1), (s2, e2) = anchors(text1), anchors(text2)
    assert utils.exact_bounds(text1, text2, s1, e1, s2, e2) == (
        text1.index(SHARED), text1.index(SHARED) + len(SHARED),
        text2.index(SHARED), text2.index(SHARED) + len(SHARED),
    )
    # Symmetric in the two texts.
    s1_, e1_, s2_, e2_ = utils.exact_bounds(text2, text1, s2, e2, s1, e1)
    assert (s2_, e2_, s1_, e1_) == utils.exact_bounds(text1, text2, s1, e1, s2, e2)
    # Case, punctuation and spacing do not count, as for the fingerprints.
    loud = "The  QUICK brown fox, jumps over the lazy DOG"
    text3 = "Other start; " + loud + ". Then more"
    s3, e3 = text3.index("brown"), text3.index("lazy") + 1
    assert utils.exact_bounds(text1, text3, s1, e1, s3, e3) == (
        text1.index(SHARED), text1.index(SHARED) + len(SHARED), text3.index(loud), text3.index(loud) + len(loud)
    )


def test_exact_bounds_stop_at_the_first_differing_word_or_the_edge_of_a_text():
    text1 = "Intro words here. " + SHARED + " and then more."
    (s1, e1) = anchors(text1)
    # A different last word: the end is that of the last matched k-gram's word.
    text2 = "Intro words here. " + SHARED.replace("dog", "cat")
    assert utils.exact_bounds(text1, text2, s1, e1, *anchors(text2, SHARED[:-3])) == (
        0, text1.index("lazy") + 4, 0, text2.index("lazy") + 4
    )
    # The passage is the whole of one text: its bounds are the text's.
    assert utils.exact_bounds(text1, SHARED, s1, e1, *anchors(SHARED)) == (
        text1.index(SHARED), text1.index(SHARED) + len(SHARED), 0, len(SHARED)
    )
    padded = "  " + SHARED + " "  # bounds fall on the first and last word, not the whitespace
    assert utils.exact_bounds(padded, SHARED, *anchors(padded), *anchors(SHARED)) == (2, 2 + len(SHARED), 0, len(SHARED))
    # Anchors that do not agree (a hash collision) leave the span as given.
    assert utils.exact_bounds("aaa bbb ccc", "xxx yyy zzz", 4, 9, 4, 9) == (4, 9, 4, 9)
    with pytest.raises(ValueError):
        utils.exact_bounds(text1, text1, s1, e1, s1, e1, window=0)


def test_exact_bounds_walk_back_through_windows_without_trusting_a_cut_word():
    prefix = " ".join(f"w{i}" for i in range(300))  # far longer than the first windows
    text1 = "alpha " + prefix + " " + SHARED + " end"
    text2 = "beta gamma " + prefix + " " + SHARED + " fin"
    expected = (text1.index(prefix), text1.index(SHARED) + len(SHARED), text2.index(prefix), text2.index(SHARED) + len(SHARED))
    for window in (1, 7, 16, 1024, 10_000):
        assert utils.exact_bounds(text1, text2, *anchors(text1), *anchors(text2), window=window) == expected
    # A window edge falling inside "abcdef" must not match its tail against the
    # other text's: the word before the passage differs, so the span starts at "abcdef".
    text1 = "xx abcdef " + SHARED
    text2 = "yy abcdef " + SHARED
    for window in range(1, 12):
        assert utils.exact_bounds(text1, text2, *anchors(text1), *anchors(text2), window=window) == (3, len(text1), 3, len(text2))
