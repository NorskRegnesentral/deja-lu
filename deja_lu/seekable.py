"""Seekable compressed corpus files: random access at a decompressed offset.

A plain compressed file is one stream: reading a line at a known offset means
decompressing everything before it.  The index records where every document's
line is (see ``indexes.py``), which is only worth something if the corpus files
are *seekable*: cut into blocks of ``BLOCK_SIZE`` uncompressed bytes that are
decompressed independently, with a table of where each block is.  Two standard
layouts, both read by the usual tools (``zstd``, ``gunzip``, Python's ``gzip``):

- ``.zst``: the zstd *seekable format* -- one zstd frame per block, then a
  skippable frame holding the seek table (``(compressed, decompressed size)`` per
  frame, a footer with the frame count and the magic ``0x8F92EAB1``).
- ``.gz``: a multi-member gzip in the manner of BGZF -- one gzip member per block,
  each header carrying, in an extra-field subfield ``"DL"``, the member's compressed
  and uncompressed sizes, so that a reader finds every block by hopping from header
  to header without decompressing anything.

:func:`seekable_format` tells the layout of a file, :func:`make_seekable` converts a
plain compressed file in place (verified byte for byte), :class:`SeekableReader`
reads blocks on demand, and ``utils.open_decompressed`` hands one out for seekable
files (forward-only decoders for the others).  Run ``python -m deja_lu.seekable FILE...``
to convert files; ``Indexer.index_file`` refuses files that are not seekable.
"""

import argparse
import bisect
import gzip
import hashlib
import io
import os
import struct
import zlib
from concurrent.futures import ProcessPoolExecutor
from typing import IO, Any, Iterable, Iterator, List, Optional, Tuple

import zstandard

BLOCK_SIZE = 512 << 10  # uncompressed bytes per independently decompressed block
MAX_BLOCK_SIZE = 1 << 30  # the seek tables hold 32-bit sizes
ZSTD_LEVEL = 9
GZIP_LEVEL = 6
_ZSTD_SKIPPABLE_MAGIC = 0x184D2A5E
_ZSTD_SEEKABLE_MAGIC = 0x8F92EAB1
_GZIP_SUBFIELD = b"DL"  # our gzip extra-field subfield: member compressed size, uncompressed size (uint32 each)
_GZIP_HEADER = struct.pack("<BBBBIBBH", 0x1F, 0x8B, 8, 0x04, 0, 0, 255, 12)  # FEXTRA set, XLEN = 12


def compression_kind(file_path: str) -> Optional[str]:
    """``"zst"`` or ``"gz"`` after the file's suffix, None for an uncompressed file."""
    if file_path.endswith(".zst"):
        return "zst"
    if file_path.endswith(".gz"):
        return "gz"
    return None


def seekable_format(file_path: str) -> Optional[str]:
    """``"plain"`` for an uncompressed file, ``"zst"`` / ``"gz"`` for a compressed file
    in a seekable layout (see the module docstring), None for a compressed file that
    is not seekable."""
    kind = compression_kind(file_path)
    if kind is None:
        return "plain"
    with open(file_path, "rb") as f:
        if kind == "zst":
            f.seek(0, os.SEEK_END)
            if f.tell() < 4:
                return None
            f.seek(-4, os.SEEK_END)
            return "zst" if f.read(4) == struct.pack("<I", _ZSTD_SEEKABLE_MAGIC) else None
        return "gz" if _gzip_member_sizes(f.read(1 << 16)) is not None else None


def _gzip_member_sizes(header: bytes) -> Optional[Tuple[int, int, int]]:
    """``(compressed size, uncompressed size, header length)`` of the gzip member
    starting with ``header``, from our subfield, or None if it carries none."""
    if len(header) < 12 or header[:3] != b"\x1f\x8b\x08" or not header[3] & 0x04:
        return None
    xlen = struct.unpack_from("<H", header, 10)[0]
    pos, end = 12, 12 + xlen
    while pos + 4 <= min(end, len(header)):
        sub_id, sub_len = header[pos : pos + 2], struct.unpack_from("<H", header, pos + 2)[0]
        if sub_id == _GZIP_SUBFIELD and sub_len == 8 and pos + 12 <= len(header):
            compressed, uncompressed = struct.unpack_from("<II", header, pos + 4)
            return compressed, uncompressed, end
        pos += 4 + sub_len
    return None


def _zstd_block(chunk: bytes, level: int) -> bytes:
    """One zstd frame (with content size and checksum) holding ``chunk``."""
    return zstandard.ZstdCompressor(level=level, write_content_size=True, write_checksum=True).compress(chunk)


def _gzip_block(chunk: bytes, level: int) -> bytes:
    """One gzip member holding ``chunk``, its sizes in the header's extra field."""
    compressor = zlib.compressobj(level, zlib.DEFLATED, -15)
    deflated = compressor.compress(chunk) + compressor.flush()
    total = len(_GZIP_HEADER) + 12 + len(deflated) + 8
    if total > 0xFFFFFFFF or len(chunk) > 0xFFFFFFFF:
        raise ValueError("a gzip block must stay below 4 GiB")
    extra = _GZIP_SUBFIELD + struct.pack("<HII", 8, total, len(chunk))
    return _GZIP_HEADER + extra + deflated + struct.pack("<II", zlib.crc32(chunk) & 0xFFFFFFFF, len(chunk) & 0xFFFFFFFF)


def _compress_block(args) -> bytes:
    kind, level, chunk = args
    return _zstd_block(chunk, level) if kind == "zst" else _gzip_block(chunk, level)


def write_seekable(
    file_path: str, chunks: Iterable[bytes], kind: Optional[str] = None, level: Optional[int] = None, n_workers: int = 1
) -> int:
    """Write ``chunks`` (each at most ``MAX_BLOCK_SIZE`` bytes; one block each) as a
    seekable ``.zst`` or ``.gz`` file (``kind`` defaults to the suffix of
    ``file_path``), compressing the blocks in ``n_workers`` processes.  Returns the
    number of bytes written."""
    kind = kind or compression_kind(file_path)
    if kind not in ("zst", "gz"):
        raise ValueError(f"{file_path}: a seekable file is a .zst or .gz file")
    level = level if level is not None else (ZSTD_LEVEL if kind == "zst" else GZIP_LEVEL)

    def sized() -> Iterator[Tuple[bytes, int]]:
        for chunk in chunks:
            if len(chunk) > MAX_BLOCK_SIZE:
                raise ValueError(f"a block of {len(chunk):,} bytes exceeds MAX_BLOCK_SIZE ({MAX_BLOCK_SIZE:,})")
            if chunk:
                yield chunk, len(chunk)

    def blocks() -> Iterator[Tuple[bytes, int]]:
        """``(compressed block, uncompressed size)``, in order (empty chunks skipped)."""
        if n_workers <= 1:
            for chunk, n in sized():
                yield _compress_block((kind, level, chunk)), n
            return
        with ProcessPoolExecutor(n_workers) as pool:
            pending: List[Tuple[Any, int]] = []
            for chunk, n in sized():
                if len(pending) >= 2 * n_workers:
                    future, size = pending.pop(0)
                    yield future.result(), size
                pending.append((pool.submit(_compress_block, (kind, level, chunk)), n))
            for future, size in pending:
                yield future.result(), size

    table: List[Tuple[int, int]] = []
    with open(file_path, "wb") as out:
        for block, n in blocks():
            out.write(block)
            table.append((len(block), n))
        if kind == "gz" and not table:
            out.write(_gzip_block(b"", level))  # an empty gzip file is not a valid one
        if kind == "zst":
            entries = b"".join(struct.pack("<II", c, d) for c, d in table)
            footer = struct.pack("<IBI", len(table), 0, _ZSTD_SEEKABLE_MAGIC)
            out.write(struct.pack("<II", _ZSTD_SKIPPABLE_MAGIC, len(entries) + len(footer)) + entries + footer)
        return out.tell()


def iter_blocks(data: bytes, block_size: int = BLOCK_SIZE) -> Iterator[bytes]:
    """``data`` cut into pieces of ``block_size`` bytes (the last one shorter)."""
    for start in range(0, len(data), block_size):
        yield data[start : start + block_size]


class SeekableReader(io.RawIOBase):
    """Random access to the decompressed contents of a seekable ``.zst`` or ``.gz``
    file (see the module docstring): a raw binary stream whose ``seek`` and ``read``
    decompress only the blocks they touch (the last block read is kept).  Wrap it in
    ``io.BufferedReader`` to iterate over lines."""

    def __init__(self, file_path: str, kind: Optional[str] = None):
        super().__init__()
        self.file_path = file_path
        self.kind = kind or compression_kind(file_path)
        if self.kind not in ("zst", "gz"):
            raise ValueError(f"{file_path}: a seekable file is a .zst or .gz file")
        self._fh = open(file_path, "rb")
        try:
            self._starts, self._ustarts = self._read_table()
        except Exception:
            self._fh.close()
            raise
        self._pos = 0
        self._cached: Tuple[int, bytes] = (-1, b"")
        self._dctx = zstandard.ZstdDecompressor() if self.kind == "zst" else None
        self.blocks_decoded = 0  # statistics: blocks decompressed so far

    def _read_table(self) -> Tuple[List[int], List[int]]:
        """Compressed and decompressed start offsets of the blocks, each list with the
        total appended."""
        fh = self._fh
        sizes: List[Tuple[int, int]] = []
        if self.kind == "zst":
            fh.seek(0, os.SEEK_END)
            file_size = fh.tell()
            if file_size < 17:
                raise ValueError(f"{self.file_path} is not a seekable zstd file")
            fh.seek(-9, os.SEEK_END)
            n_frames, descriptor, magic = struct.unpack("<IBI", fh.read(9))
            if magic != _ZSTD_SEEKABLE_MAGIC:
                raise ValueError(f"{self.file_path} is not a seekable zstd file (no seek table)")
            entry = 12 if descriptor & 0x80 else 8
            table_size = n_frames * entry + 9
            if table_size + 8 > file_size:
                raise ValueError(f"{self.file_path}: corrupt seek table")
            fh.seek(file_size - table_size - 8)
            skippable_magic, frame_size = struct.unpack("<II", fh.read(8))
            if skippable_magic != _ZSTD_SKIPPABLE_MAGIC or frame_size != table_size:
                raise ValueError(f"{self.file_path}: corrupt seek table")
            entries = fh.read(n_frames * entry)
            for i in range(n_frames):
                compressed, decompressed = struct.unpack_from("<II", entries, i * entry)
                sizes.append((compressed, decompressed))
            if sum(c for c, _ in sizes) != file_size - table_size - 8:
                raise ValueError(f"{self.file_path}: the seek table does not cover the file")
        else:
            fh.seek(0, os.SEEK_END)
            file_size = fh.tell()
            pos = 0
            while pos < file_size:
                fh.seek(pos)
                head = fh.read(12)
                found = _gzip_member_sizes(head + fh.read(struct.unpack_from("<H", head, 10)[0])) if len(head) == 12 else None
                if found is None:
                    raise ValueError(f"{self.file_path} is not a seekable gzip file (member at byte {pos:,} has no size subfield)")
                compressed, decompressed, _ = found
                if compressed <= 0:
                    raise ValueError(f"{self.file_path}: corrupt gzip member table")
                sizes.append((compressed, decompressed))
                pos += compressed
            if pos != file_size:
                raise ValueError(f"{self.file_path}: corrupt gzip member table")
        starts, ustarts = [0], [0]
        for compressed, decompressed in sizes:
            starts.append(starts[-1] + compressed)
            ustarts.append(ustarts[-1] + decompressed)
        return starts, ustarts

    @property
    def size(self) -> int:
        """Decompressed size."""
        return self._ustarts[-1]

    @property
    def n_blocks(self) -> int:
        return len(self._starts) - 1

    def block_of(self, offset: int) -> int:
        """Index of the block holding the decompressed byte ``offset``."""
        return min(bisect.bisect_right(self._ustarts, offset) - 1, self.n_blocks - 1)

    def _block(self, i: int) -> bytes:
        if self._cached[0] != i:
            self._fh.seek(self._starts[i])
            data = self._fh.read(self._starts[i + 1] - self._starts[i])
            expected = self._ustarts[i + 1] - self._ustarts[i]
            if self.kind == "zst":
                block = self._dctx.decompress(data, max_output_size=max(expected, 1))  # type: ignore[union-attr]
            else:
                header_length = _gzip_member_sizes(data)[2]  # type: ignore[index]
                block = zlib.decompress(data[header_length:-8], -15)
                crc, size = struct.unpack("<II", data[-8:])
                if zlib.crc32(block) & 0xFFFFFFFF != crc or len(block) & 0xFFFFFFFF != size:
                    raise ValueError(f"{self.file_path}: gzip block {i} fails its checksum")
            if len(block) != expected:
                raise ValueError(f"{self.file_path}: block {i} decompresses to {len(block):,} bytes, not {expected:,}")
            self._cached = (i, block)
            self.blocks_decoded += 1
        return self._cached[1]

    # io.RawIOBase interface

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self._pos, os.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise ValueError("negative seek position")
        self._pos = base + offset
        return self._pos

    def readinto(self, buffer) -> int:
        view = memoryview(buffer).cast("B")
        filled = 0
        while filled < len(view) and self._pos < self.size:
            i = self.block_of(self._pos)
            block = self._block(i)
            start = self._pos - self._ustarts[i]
            take = min(len(view) - filled, len(block) - start)
            view[filled : filled + take] = block[start : start + take]
            filled += take
            self._pos += take
        return filled

    def close(self) -> None:
        fh = getattr(self, "_fh", None)
        if fh is not None and not self.closed:
            fh.close()
        super().close()


def make_seekable(
    file_path: str,
    output_path: Optional[str] = None,
    block_size: int = BLOCK_SIZE,
    level: Optional[int] = None,
    n_workers: Optional[int] = None,
    force: bool = False,
) -> bool:
    """Convert a compressed ``.zst`` / ``.gz`` file into its seekable layout (see the
    module docstring), in place unless ``output_path`` is given: the new file is
    written next to the original, read back and checked to decompress to the very
    same bytes, and only then moved into place.  Returns False without doing
    anything for an uncompressed file or one that is seekable already (so the
    conversion can be rerun), True once converted.  With ``force``, a seekable file
    is converted again (e.g. to other blocks or another level)."""
    kind = compression_kind(file_path)
    if kind is None:
        return False
    already = seekable_format(file_path) is not None
    if already and not force:
        return False
    if not 0 < block_size <= MAX_BLOCK_SIZE:
        raise ValueError(f"block_size must be in (0, {MAX_BLOCK_SIZE:,}]")
    n_workers = n_workers or len(os.sched_getaffinity(0))
    target = output_path or file_path
    tmp_path = f"{target}.seekable-tmp.{kind}"  # same suffix: readable back as a seekable file
    digest = hashlib.blake2b()

    def chunks() -> Iterator[bytes]:
        with (SeekableReader(file_path, kind) if already else open_forward(file_path)) as f:
            while True:
                chunk = read_up_to(f, block_size)
                if not chunk:
                    return
                digest.update(chunk)
                yield chunk

    print(f"{'Re-blocking' if already else 'Converting'} {file_path} into a seekable {kind} file "
          f"({block_size:,}-byte blocks) with {n_workers} workers...", flush=True)
    try:
        write_seekable(tmp_path, chunks(), kind, level, n_workers)
        check = hashlib.blake2b()
        with SeekableReader(tmp_path, kind) as reader:
            for chunk in iter(lambda: reader.read(block_size), b""):
                check.update(chunk)
        if check.digest() != digest.digest():
            raise RuntimeError(f"{tmp_path} does not decompress to the contents of {file_path}")
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    os.replace(tmp_path, target)
    print(f"Done: {target} ({os.path.getsize(target):,} bytes).", flush=True)
    return True


def read_up_to(f: IO[bytes], n: int) -> bytes:
    """``n`` bytes from ``f``, fewer only at the end (decompressing readers may
    return short reads)."""
    parts, remaining = [], n
    while remaining > 0:
        chunk = f.read(remaining)
        if not chunk:
            break
        parts.append(chunk)
        remaining -= len(chunk)
    return b"".join(parts)


def open_forward(file_path: str) -> IO[bytes]:
    """The forward-only decoder of a .zst / .gz file, or the file itself."""
    if file_path.endswith(".zst"):
        dctx = zstandard.ZstdDecompressor(max_window_size=2**31)
        try:
            return dctx.stream_reader(open(file_path, "rb"), read_across_frames=True)
        except TypeError:  # older python-zstandard: single-frame files only
            return dctx.stream_reader(open(file_path, "rb"))
    elif file_path.endswith(".gz"):
        return gzip.open(file_path, "rb")
    return open(file_path, "rb")


def _main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m deja_lu.seekable",
        description="Convert .jsonl.zst / .jsonl.gz corpus files into their seekable layout, in place "
        "(verified byte for byte before the original is replaced; files already seekable are skipped).",
    )
    parser.add_argument("paths", nargs="+", help="Compressed files, or directories whose .jsonl.zst / .jsonl.gz files are converted")
    parser.add_argument("--block-size-mb", type=float, default=BLOCK_SIZE / 2**20, help="Uncompressed MiB per block (default %(default)s)")
    parser.add_argument("--level", type=int, default=None, help=f"Compression level (default {ZSTD_LEVEL} for zstd, {GZIP_LEVEL} for gzip)")
    parser.add_argument("--workers", type=int, default=None, help="Compression processes (default: the CPUs available)")
    parser.add_argument("--force", action="store_true", help="Convert files that are seekable already (e.g. to other blocks)")
    args = parser.parse_args()
    files: List[str] = []
    for path in args.paths:
        if os.path.isdir(path):
            files.extend(sorted(os.path.join(path, name) for name in os.listdir(path) if name.endswith((".jsonl.zst", ".jsonl.gz"))))
        else:
            files.append(path)
    n_converted = 0
    for path in files:
        if make_seekable(path, block_size=int(args.block_size_mb * 2**20), level=args.level, n_workers=args.workers, force=args.force):
            n_converted += 1
        else:
            print(f"{path}: already seekable (or not compressed), left as is.", flush=True)
    print(f"{n_converted} of {len(files)} file(s) converted.")


if __name__ == "__main__":
    _main()
