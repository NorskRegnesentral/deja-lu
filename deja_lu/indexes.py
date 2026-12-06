"""Disk-based double index of winnowed document fingerprints.

The index connects two views of the same data, sharing one fingerprint
vocabulary and one document id space:

- the **forward** index: ``doc_id -> [(fingerprint, position), ...]``
- the **inverse** index: ``fingerprint -> [doc_id, ...]`` (sorted, no positions)

Think of the corpus as a sparse boolean matrix *documents x fingerprints*; the
forward index is its CSR form (rows = documents, with the token position as cell
data) and the inverse index its CSC form (columns = fingerprints).

Fingerprints are referred to by their **fingerprint id**: the row number of the
hash in the sorted ``fingerprints.npy``. Forward entries store that id rather than
the 64-bit hash, so following a document's fingerprints into the inverse index is a
direct array access, not a search.

An index directory contains (all arrays are ``.npy`` files, memory-mapped on load):

- ``meta.json``: winnower parameters (see ``winnower.Winnower.to_metadata``);
  written last, its presence marks a complete index directory
- ``fingerprints.npy``: sorted uint64 hashes, one per distinct fingerprint
- ``fingerprint_blocks.npy``: every ``FINGERPRINT_BLOCK``-th entry of
  ``fingerprints.npy``, the in-RAM top level of the fingerprint lookup
- ``forward_bounds.npy`` (uint64, ``n_docs + 1``) and ``forward_entries.npy``
  (``FORWARD_DTYPE``): the entries of document ``d`` are
  ``forward_entries[forward_bounds[d]:forward_bounds[d + 1]]``, in position order
- ``inverse_bounds.npy`` (uint64, ``n_fingerprints + 1``) and ``inverse_docs.npy``
  (uint32): the documents of fingerprint ``f`` are
  ``inverse_docs[inverse_bounds[f]:inverse_bounds[f + 1]]``, sorted and distinct
- ``doc_name_offsets.npy`` / ``doc_name_bytes.npy``: UTF-8 document names,
  concatenated, indexed by doc id
- ``doc_name_order.npy``: doc ids sorted by name, for name -> doc id lookup
  (TO REVISIT: check whether this lookup is needed and what it costs in storage)

Doc ids are assigned by the builder in a pseudo-random order, not in corpus order,
so that operations such as taking the minimum doc id of an inverse list are not
biased towards the documents processed first.

The layout follows FindMyText's ``DiskBasedIndex`` (``findmytext/indexing.py``),
with a single ``bounds`` array per list structure instead of ``offsets`` +
``lengths``, entry indices instead of byte offsets, and no positions in the
inverse index. Building the index is out of scope here: :meth:`DiskBasedDoubleIndex.save`
only serialises already prepared arrays.
"""

import itertools
import json
import os
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from . import winnower

FP_ID_DTYPE = np.uint32  # row number into fingerprints.npy
DOC_ID_DTYPE = np.uint32
BOUNDS_DTYPE = np.uint64
FORWARD_DTYPE = np.dtype([("fp", FP_ID_DTYPE), ("position", np.uint32)])

# Fingerprints per block of the two-level lookup: 512 uint64 = one 4 KiB page.
FINGERPRINT_BLOCK = 512

META_FILE = "meta.json"
FINGERPRINTS_FILE = "fingerprints.npy"
FINGERPRINT_BLOCKS_FILE = "fingerprint_blocks.npy"
FORWARD_BOUNDS_FILE = "forward_bounds.npy"
FORWARD_ENTRIES_FILE = "forward_entries.npy"
INVERSE_BOUNDS_FILE = "inverse_bounds.npy"
INVERSE_DOCS_FILE = "inverse_docs.npy"
DOC_NAME_OFFSETS_FILE = "doc_name_offsets.npy"
DOC_NAME_BYTES_FILE = "doc_name_bytes.npy"
DOC_NAME_ORDER_FILE = "doc_name_order.npy"


class DiskBasedDoubleIndex:
    """Read access to a forward + inverse fingerprint index directory.

    All arrays are memory-mapped, so opening an index costs no RAM beyond the
    small ``fingerprint_blocks`` array; list bodies are read on demand.
    """

    def __init__(self, index_dir: str, n_workers: int = 1):
        """Open the index in ``index_dir``.

        ``n_workers`` threads read the lookup arrays and list bodies in parallel
        (useful on cold or network storage); the default of one avoids a pool.
        """
        if n_workers < 1:
            raise ValueError("n_workers must be at least 1")
        self.index_dir = index_dir
        with open(os.path.join(index_dir, META_FILE), "r", encoding="utf-8") as f:
            meta = json.load(f)
        # Round-tripping through Winnower validates hash_method and normalises the keys.
        self._meta = winnower.Winnower.from_metadata(meta).to_metadata()
        self._io_pool = ThreadPoolExecutor(max_workers=n_workers) if n_workers > 1 else None

        def load(name):
            return np.load(os.path.join(index_dir, name), mmap_mode="r")

        self.fingerprints = load(FINGERPRINTS_FILE)
        self._lookup = _TwoLevelSearch(
            self.fingerprints,
            np.load(os.path.join(index_dir, FINGERPRINT_BLOCKS_FILE)),
            read_blocks=_ArrayReader(self.fingerprints, self._io_pool).slices,
        )
        self._forward = _Lists(load(FORWARD_BOUNDS_FILE), load(FORWARD_ENTRIES_FILE), self._io_pool)
        self._inverse = _Lists(load(INVERSE_BOUNDS_FILE), load(INVERSE_DOCS_FILE), self._io_pool)
        self._doc_names = _DocNames(
            load(DOC_NAME_OFFSETS_FILE), load(DOC_NAME_BYTES_FILE), load(DOC_NAME_ORDER_FILE)
        )
        if len(self._forward) != len(self._doc_names):
            raise ValueError("forward index and document names disagree on the number of documents")
        if len(self._inverse) != len(self.fingerprints):
            raise ValueError("inverse index and fingerprints disagree on the number of fingerprints")

    # ------------------------------------------------------------------ metadata

    def get_metadata(self) -> dict:
        """Fingerprint parameters the index was built with (see ``Winnower.to_metadata``)."""
        return dict(self._meta)

    @property
    def num_documents(self) -> int:
        return len(self._doc_names)

    @property
    def num_fingerprints(self) -> int:
        """Number of distinct fingerprints (= number of inverse lists)."""
        return len(self.fingerprints)

    @property
    def num_entries(self) -> int:
        """Total number of (document, fingerprint, position) occurrences."""
        return len(self._forward.data)

    # ----------------------------------------------------------------- documents

    def doc_name(self, doc_id: int) -> str:
        """External name of document ``doc_id``."""
        return self._doc_names[doc_id]

    def doc_id(self, name: str) -> int:
        """Internal id of the document called ``name`` (``KeyError`` if absent)."""
        return self._doc_names.doc_id(name)

    # -------------------------------------------------------------- fingerprints

    def fingerprint_ids(self, hashes: np.ndarray) -> np.ndarray:
        """Fingerprint ids of the given uint64 hashes, ``-1`` where a hash is not indexed."""
        queries = np.asarray(hashes, dtype=np.uint64)
        n = len(self.fingerprints)
        if n == 0 or len(queries) == 0:
            return np.full(len(queries), -1, dtype=np.int64)
        idx = self._lookup(queries)
        # Clip first so the gather is always in bounds, then check for an exact hit.
        clipped = np.minimum(idx, n - 1)
        found = (idx < n) & (self.fingerprints[clipped] == queries)
        return np.where(found, clipped, -1)

    # ------------------------------------------------------------- forward index

    def forward(self, doc_id: int) -> np.ndarray:
        """``FORWARD_DTYPE`` entries ``(fp, position)`` of document ``doc_id``, by position."""
        return self._forward.get(doc_id)

    def forward_batch(self, doc_ids: Sequence[int]) -> List[np.ndarray]:
        """:meth:`forward` for several documents, reading the lists in disk order."""
        return self._forward.get_batch(doc_ids)

    # ------------------------------------------------------------- inverse index

    def inverse(self, fp_id: int) -> np.ndarray:
        """Sorted, distinct ids of the documents containing fingerprint ``fp_id``."""
        return self._inverse.get(fp_id)

    def inverse_batch(self, fp_ids: Sequence[int]) -> List[np.ndarray]:
        """:meth:`inverse` for several fingerprints, reading the lists in disk order."""
        return self._inverse.get_batch(fp_ids)

    # ------------------------------------------------------------------ lifetime

    def close(self) -> None:
        """Release file descriptors and the thread pool (also done on garbage collection)."""
        for lists in (getattr(self, "_forward", None), getattr(self, "_inverse", None)):
            if lists is not None:
                lists.close()
        pool = getattr(self, "_io_pool", None)
        if pool is not None:
            pool.shutdown(wait=False)
            self._io_pool = None

    def __del__(self):
        self.close()

    # -------------------------------------------------------------------- writer

    @staticmethod
    def save(
        index_dir: str,
        meta: dict,
        doc_names: Sequence[str],
        fingerprints: np.ndarray,
        forward_bounds: np.ndarray,
        forward_entries: np.ndarray,
        inverse_bounds: np.ndarray,
        inverse_docs: np.ndarray,
    ) -> None:
        """Write already prepared index arrays as an index directory.

        This is not an index builder: it validates the arrays, derives the two
        lookup helpers (``fingerprint_blocks``, ``doc_name_order``) and saves every
        file. See the module docstring for the meaning of each argument.
        """
        meta = winnower.Winnower.from_metadata(meta).to_metadata()
        fingerprints = np.ascontiguousarray(fingerprints, dtype=np.uint64)
        forward_bounds = np.ascontiguousarray(forward_bounds, dtype=BOUNDS_DTYPE)
        forward_entries = np.ascontiguousarray(forward_entries, dtype=FORWARD_DTYPE)
        inverse_bounds = np.ascontiguousarray(inverse_bounds, dtype=BOUNDS_DTYPE)
        inverse_docs = np.ascontiguousarray(inverse_docs, dtype=DOC_ID_DTYPE)
        n_docs, n_fps = len(doc_names), len(fingerprints)

        if n_docs >= 2**32 or n_fps >= 2**32:
            raise ValueError("doc ids and fingerprint ids are uint32: at most 2**32 - 1 of each")
        if n_fps > 1 and not np.all(fingerprints[1:] > fingerprints[:-1]):
            raise ValueError("fingerprints must be sorted and unique")
        _check_bounds("forward_bounds", forward_bounds, n_docs, len(forward_entries))
        _check_bounds("inverse_bounds", inverse_bounds, n_fps, len(inverse_docs))
        if len(forward_entries) and forward_entries["fp"].max() >= n_fps:
            raise ValueError("forward_entries refer to a fingerprint id beyond fingerprints")
        if len(inverse_docs) and inverse_docs.max() >= n_docs:
            raise ValueError("inverse_docs refer to a doc id beyond doc_names")
        if len(inverse_docs) > len(forward_entries):
            raise ValueError("inverse_docs cannot hold more entries than forward_entries")

        os.makedirs(index_dir, exist_ok=True)

        def save(name, array):
            np.save(os.path.join(index_dir, name), array)

        save(FINGERPRINTS_FILE, fingerprints)
        save(FINGERPRINT_BLOCKS_FILE, fingerprints[::FINGERPRINT_BLOCK])
        save(FORWARD_BOUNDS_FILE, forward_bounds)
        save(FORWARD_ENTRIES_FILE, forward_entries)
        save(INVERSE_BOUNDS_FILE, inverse_bounds)
        save(INVERSE_DOCS_FILE, inverse_docs)
        write_doc_names(index_dir, doc_names)

        # meta.json is written last: its presence marks a complete index directory.
        with open(os.path.join(index_dir, META_FILE), "w", encoding="utf-8") as f:
            json.dump(meta, f)


def write_doc_names(index_dir: str, doc_names: Sequence[str]) -> None:
    """Write the doc id -> name table (``doc_name_offsets``, ``doc_name_bytes``) and
    the name -> doc id helper ``doc_name_order`` for ``doc_names[doc_id]``.

    TO REVISIT with the name -> id lookup itself: ``doc_name_order`` sorts every
    name in RAM.
    """
    n_docs = len(doc_names)
    encoded = [str(name).encode("utf-8") for name in doc_names]
    sizes = np.fromiter((len(b) for b in encoded), dtype=np.uint64, count=n_docs)
    offsets = np.zeros(n_docs + 1, dtype=np.uint64)
    np.cumsum(sizes, out=offsets[1:])
    np.save(os.path.join(index_dir, DOC_NAME_OFFSETS_FILE), offsets)
    np.save(os.path.join(index_dir, DOC_NAME_BYTES_FILE), np.frombuffer(b"".join(encoded), dtype=np.uint8))
    order = sorted(range(n_docs), key=encoded.__getitem__)
    np.save(os.path.join(index_dir, DOC_NAME_ORDER_FILE), np.asarray(order, dtype=DOC_ID_DTYPE))


def _check_bounds(name: str, bounds: np.ndarray, n_lists: int, n_data: int) -> None:
    if len(bounds) != n_lists + 1:
        raise ValueError(f"{name} must have {n_lists + 1} entries, got {len(bounds)}")
    if bounds[0] != 0 or bounds[-1] != n_data:
        raise ValueError(f"{name} must start at 0 and end at {n_data}")
    if n_lists and np.any(bounds[1:] < bounds[:-1]):
        raise ValueError(f"{name} must be non-decreasing")


class _Lists:
    """One CSR-style structure: list ``i`` is ``data[bounds[i]:bounds[i + 1]]``.

    Used for both the forward index (data = ``FORWARD_DTYPE`` entries) and the
    inverse index (data = doc ids).
    """

    def __init__(
        self, bounds: np.memmap, data: np.memmap, pool: Optional[ThreadPoolExecutor] = None
    ):
        self.bounds = bounds
        self.data = data
        self._pool = pool
        self._bounds_reader = _ArrayReader(bounds, pool)
        # Raw fd (not a file object) so os.pread can be called concurrently from
        # multiple threads without a shared seek position.
        self._fd = os.open(data.filename, os.O_RDONLY)

    def __len__(self) -> int:
        return len(self.bounds) - 1

    def get(self, i: int) -> np.ndarray:
        return self.data[int(self.bounds[i]) : int(self.bounds[i + 1])]

    def get_batch(self, ids: Sequence[int]) -> List[np.ndarray]:
        """Lists ``ids``, in the order given; reads are issued in file order."""
        ids = [int(i) for i in ids]
        if not ids:
            return []
        # One 2-entry read per id gives start and end at once.
        pairs = list(self._bounds_reader.slices(ids, 2))
        starts = np.fromiter((p[0] for p in pairs), dtype=np.int64, count=len(ids))
        ends = np.fromiter((p[1] for p in pairs), dtype=np.int64, count=len(ids))
        size = self.data.dtype.itemsize
        order = np.argsort(starts, kind="stable")
        spans = [
            (self.data.offset + int(starts[k]) * size, int(ends[k] - starts[k]) * size)
            for k in order
        ]
        results: List[Optional[np.ndarray]] = [None] * len(ids)
        for k, raw in zip(order.tolist(), _pread_spans(self._fd, spans, self._pool)):
            results[k] = np.frombuffer(raw, dtype=self.data.dtype)
        return results  # type: ignore[return-value]

    def close(self) -> None:
        if getattr(self, "_fd", -1) >= 0:
            os.close(self._fd)
            self._fd = -1

    def __del__(self):
        self.close()


class _DocNames:
    """Disk-backed mapping between doc ids and external names.

    ``offsets`` (uint64, ``n_docs + 1``) and ``flat`` (uint8 UTF-8 bytes) give
    id -> name; ``order`` (doc ids sorted by name) gives name -> id by binary search.
    """

    def __init__(self, offsets: np.ndarray, flat: np.ndarray, order: np.ndarray):
        self._offsets = offsets
        self._flat = flat
        self._order = order

    def __len__(self) -> int:
        return len(self._offsets) - 1

    def _raw(self, i: int) -> bytes:
        return self._flat[int(self._offsets[i]) : int(self._offsets[i + 1])].tobytes()

    def __getitem__(self, i: int) -> str:
        return self._raw(i).decode("utf-8")

    def doc_id(self, name: str) -> int:
        target = str(name).encode("utf-8")
        pos = bisect_left(self._order, target, key=lambda d: self._raw(int(d)))
        if pos < len(self._order) and self._raw(int(self._order[pos])) == target:
            return int(self._order[pos])
        raise KeyError(name)


# ---------------------------------------------------------------------------
# Parallel-read helpers, carried over from findmytext/indexing.py.
# ---------------------------------------------------------------------------


def _pread_spans(
    fd: int, spans: List[Tuple[int, int]], pool: Optional[ThreadPoolExecutor] = None
) -> Iterator[bytes]:
    """Yield the ``size`` bytes at ``offset`` of ``fd`` for each ``(offset, size)``
    span, in the order given.

    os.pread has no shared seek position and releases the GIL, so with a thread pool
    the reads overlap, which is what pays off on cold or network storage.
    """
    if pool is None:
        return (os.pread(fd, size, offset) for offset, size in spans)

    def read(batch):
        return [os.pread(fd, size, offset) for offset, size in batch]

    # A few batches per thread rather than one task per read: dispatching a task
    # costs more than a read served from the page cache.
    step = max(1, len(spans) // (4 * pool._max_workers))
    batches = [spans[i : i + step] for i in range(0, len(spans), step)]
    return itertools.chain.from_iterable(pool.map(read, batches))


class _ArrayReader:
    """Random access to a memory-mapped .npy array, through a thread pool if given one.

    Entries of a mapped array are fetched by page faults, one blocking round trip at
    a time on cold or network storage.  With a pool they are read from the file
    instead (see ``_pread_spans``), which overlaps the round trips; without one they
    are served by the memory map.
    """

    def __init__(self, array: np.memmap, pool: Optional[ThreadPoolExecutor] = None):
        self.array = array
        self._pool = pool
        self._fd = os.open(array.filename, os.O_RDONLY) if pool is not None else -1

    def slices(self, starts: List[int], count: int) -> Iterator[np.ndarray]:
        """Yield ``array[s : s + count]`` for each ``s`` in ``starts``."""
        array = self.array
        if self._pool is None:
            return (array[s : s + count] for s in starts)
        size = array.dtype.itemsize
        spans = [(array.offset + s * size, count * size) for s in starts]
        return (
            np.frombuffer(data, dtype=array.dtype)
            for data in _pread_spans(self._fd, spans, self._pool)
        )

    def take(self, idx: np.ndarray) -> np.ndarray:
        """Return ``array[idx]``."""
        if self._pool is None or not len(idx):
            return self.array[idx]
        return np.concatenate(list(self.slices(idx.tolist(), 1)))

    def __del__(self):
        if getattr(self, "_fd", -1) >= 0:
            os.close(self._fd)
            self._fd = -1


class _TwoLevelSearch:
    """searchsorted over a memory-mapped sorted array with one page fault per query.

    A plain binary search over a 16 GB fingerprint array touches ~30 random pages per
    query.  Here the array is split into blocks of `block` entries (one 4 KiB page for
    uint64); the first entry of each block is kept in RAM (0.2% of the array), located
    with an in-memory binary search, and only the matching block is then searched on
    disk.  Positions returned are identical to np.searchsorted(array, queries).

    ``block_starts`` must equal ``array[::block]`` (``DiskBasedDoubleIndex.save``
    writes it to fingerprint_blocks.npy).  ``read_blocks(starts, count)`` yields
    ``array[s : s + count]`` for each ``s`` in ``starts`` (default: slices of
    ``array``; see ``_ArrayReader.slices`` for parallel reads).
    """

    def __init__(
        self,
        array: np.ndarray,
        block_starts: np.ndarray,
        block: int = FINGERPRINT_BLOCK,
        read_blocks: Optional[Callable[[List[int], int], Iterator[np.ndarray]]] = None,
    ):
        self.array = array
        self.block = block
        self.block_starts = block_starts  # in RAM, 0.2% of the array
        self.read_blocks = read_blocks or (
            lambda starts, count: (array[s : s + count] for s in starts)
        )

    def __call__(self, queries: np.ndarray) -> np.ndarray:
        # Block b holds array[b*block:(b+1)*block]; the query belongs to the last block
        # whose first entry is <= query, i.e. searchsorted(side="right") - 1.
        blocks = np.searchsorted(self.block_starts, queries, side="right") - 1
        blocks = np.maximum(blocks, 0)
        # Group the queries by block: order[lo:hi] are the queries of one block.
        order = np.argsort(blocks, kind="stable")
        unique_blocks, first = np.unique(blocks[order], return_index=True)
        bounds = np.append(first, len(queries)).tolist()
        starts = (unique_blocks * self.block).tolist()
        result = np.empty(len(queries), dtype=np.int64)
        chunks = self.read_blocks(starts, self.block)  # one read per block
        for start, lo, hi, chunk in zip(starts, bounds, bounds[1:], chunks):
            group = order[lo:hi]
            result[group] = start + np.searchsorted(chunk, queries[group])
        return result
