"""Building and merging double fingerprint indexes (see indexes.py for the format).

Indexing pipeline
-----------------
build_index() turns one corpus file into one index in a single call, and
merge_indexes() combines several indexes into one.  Under the hood this is a
two-step process, which can also be driven separately (e.g. one job per corpus
file on a cluster, then one merge):

Step 1 — Build intermediate shards  (Indexer.index_file)
    Each document is tokenised and run through the winnowing algorithm to produce
    (fingerprint, position) pairs.  The pairs are accumulated in a ShardBuffer in
    the main process and periodically flushed as a shard directory in the final
    on-disk format, so every shard is itself a valid DiskBasedDoubleIndex.  Doc
    ids within a shard are a seeded random permutation of the insertion order.
    Parallel extraction keeps a bounded number of batches in flight.

Step 2 — Merge into a single index  (Merger.merge)
    Merged doc ids interleave the inputs proportionally (_interleave), so that they
    stay pseudo-random while any merged doc id range remains a contiguous local
    range of every input.  Likewise, the 64-bit fingerprint space is split into
    ranges holding about the same number of inverse entries, each a contiguous
    slice of every input since the inverse index is ordered by fingerprint.  The
    merge then takes three parallel passes over preallocated output files:

    1. count the distinct fingerprints of every range, which fixes the id of the
       first fingerprint of each range in the merged vocabulary;
    2. per fingerprint range: gather the slices, sort, and write in place the
       merged fingerprints, inverse lists, and a translation table from each
       input's fingerprint ids to the merged ones;
    3. per doc id range: gather each input's documents, translate the fingerprint
       ids, and write the forward entries and bounds in place.

    Every entry is read and written once; the translation tables are deleted at the end.
"""

import argparse
import json
import multiprocessing as mp
import os
import shutil
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import psutil

from . import indexes, utils, winnower
from .indexes import DiskBasedDoubleIndex


def build_index(
    corpus_file: str,
    index_dir: str,
    length: int = 4,
    window_size: int = 6,
    n_workers: Optional[int] = None,
    max_memory_gb: Optional[float] = None,
    stop_after: Optional[int] = None,
    delete_existing: bool = False,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
    seed: int = 0,
) -> DiskBasedDoubleIndex:
    """Index one corpus file into a single double index and open it.

    This runs both steps of the pipeline: the shards are written to index_dir/shards,
    merged into index_dir and deleted.  index_dir is complete once it holds a
    meta.json; if a build is interrupted during the merge, the shards are left in
    place and ``merge_indexes(index_dir + "/shards", index_dir)`` resumes it.

    Args:
        corpus_file: Path to the corpus (.jsonl, .jsonl.gz or .jsonl.zst); one JSON
            object per line with a unique "id" and a "text".
        index_dir: Directory of the resulting index.
        length: k-gram length for fingerprinting (default 4).
        window_size: Winnowing window size (default 6).
        n_workers: Number of processes, for fingerprinting and for merging
            (default: the CPUs available to this process).
        max_memory_gb: Memory budget, for the shard buffer and the merge workers
            (default: 80% of the memory currently available; set it explicitly
            inside a SLURM job or a container, whose limits are not detected).
        stop_after: If set, index only the first stop_after documents.
        delete_existing: If True, an existing index_dir is deleted first; otherwise a
            directory already holding an index raises an error.
        min_length: If set, only index documents with at least this many characters.
        max_length: If set, only index documents with at most this many characters.
        seed: Seed of the pseudo-random assignment of doc ids (default 0).
    """
    if os.path.exists(index_dir):
        if delete_existing:
            shutil.rmtree(index_dir)
        elif os.path.isfile(os.path.join(index_dir, indexes.META_FILE)):
            raise ValueError(f"{index_dir} already holds an index; pass delete_existing=True to rebuild it")
    shards_dir = os.path.join(index_dir, "shards")

    indexer = Indexer(length, window_size, n_workers, max_memory_gb, seed)
    shards = indexer.index_file(corpus_file, shards_dir, stop_after, min_length=min_length, max_length=max_length)
    if not shards:
        raise ValueError(f"No documents to index in {corpus_file}")
    if len(shards) == 1:  # a single shard already is the final index
        for name in os.listdir(shards[0]):
            os.replace(os.path.join(shards[0], name), os.path.join(index_dir, name))
    else:
        Merger(n_workers, max_memory_gb).merge(shards, index_dir)
    shutil.rmtree(shards_dir)
    return DiskBasedDoubleIndex(index_dir)


def merge_indexes(
    sources: Union[str, os.PathLike, Sequence[Union[str, os.PathLike]]],
    output_dir: Union[str, os.PathLike],
    n_workers: Optional[int] = None,
    max_memory_gb: Optional[float] = None,
    delete_existing: bool = False,
) -> DiskBasedDoubleIndex:
    """Merge several indexes into a single double index and open it.

    Args:
        sources: Either a list of index directories (shards written by
            Indexer.index_file, outputs of build_index or of a previous merge), or a
            single directory whose subdirectories holding a meta.json are merged, in
            sorted name order.
        output_dir: Directory of the merged index.
        n_workers: Number of processes merging in parallel (default: the CPUs
            available to this process).
        max_memory_gb: Memory budget shared by the workers (default: 80% of the
            memory currently available; set it explicitly inside a SLURM job or a
            container, whose limits are not detected).
        delete_existing: If True, an existing output_dir is deleted first; otherwise a
            directory already holding an index raises an error.

    Document ids are assumed to be unique across the inputs: no deduplication is
    performed.
    """
    if isinstance(sources, (str, os.PathLike)):
        index_dirs = _find_indexes(os.fspath(sources))
    else:
        index_dirs = [os.fspath(d) for d in sources]
    output_dir = os.fspath(output_dir)
    for index_dir in index_dirs:
        if not os.path.isfile(os.path.join(index_dir, indexes.META_FILE)):
            raise ValueError(f"{index_dir} does not hold an index (no meta.json)")
    if os.path.exists(output_dir):
        if delete_existing:
            shutil.rmtree(output_dir)
        elif os.path.isfile(os.path.join(output_dir, indexes.META_FILE)):
            raise ValueError(f"{output_dir} already holds an index; pass delete_existing=True to replace it")
    Merger(n_workers, max_memory_gb).merge(index_dirs, output_dir)
    return DiskBasedDoubleIndex(output_dir)


def _find_indexes(parent_dir: str) -> List[str]:
    """Subdirectories of parent_dir holding a meta.json, in sorted name order."""
    if not os.path.isdir(parent_dir):
        raise ValueError(f"Provided path {parent_dir} is not a directory")
    index_dirs = [
        os.path.join(parent_dir, name)
        for name in sorted(os.listdir(parent_dir))
        if os.path.isfile(os.path.join(parent_dir, name, indexes.META_FILE))
    ]
    if not index_dirs:
        raise ValueError(f"No index shards found in {parent_dir}")
    return index_dirs


def _resolve_resources(n_workers: Optional[int], max_memory_gb: Optional[float]) -> Tuple[int, float]:
    """Default to the CPUs available to this process and 80% of the available memory."""
    if n_workers is None:
        process = psutil.Process()
        n_workers = len(process.cpu_affinity()) if hasattr(process, "cpu_affinity") else psutil.cpu_count()
    if max_memory_gb is None:
        max_memory_gb = 0.8 * psutil.virtual_memory().available / 2**30
    if n_workers < 1 or max_memory_gb <= 0:
        raise ValueError("n_workers and max_memory_gb must be positive")
    return n_workers, max_memory_gb


#####################################################
# STEP 1: BUILDING OF INDEX SHARDS FROM CORPUS
#####################################################


class Indexer:
    """Builds index shards from corpus files with fixed fingerprinting settings and
    resource limits.

    Args:
        length: k-gram length for fingerprinting (default 4).
        window_size: Winnowing window size (default 6).
        n_workers: Process budget, including the parent that reads and inserts.
            Values above one use n_workers - 1 fingerprint workers; n_workers=1
            fingerprints directly in the parent (default: the CPUs available to
            this process).
        max_memory_gb: Memory budget for the shard buffer; a shard is written
            whenever the buffer would exceed it (default: 80% of the memory
            currently available).
        seed: Seed of the pseudo-random assignment of doc ids within each shard
            (default 0; shard k uses the generator seeded with (seed, k)).
    """

    def __init__(
        self,
        length: int = 4,
        window_size: int = 6,
        n_workers: Optional[int] = None,
        max_memory_gb: Optional[float] = None,
        seed: int = 0,
    ):
        self.n_workers, self.max_memory_gb = _resolve_resources(n_workers, max_memory_gb)
        self.winnower = winnower.Winnower(length=length, window_size=window_size)
        self.max_entries = int(self.max_memory_gb * 2**30 / ShardBuffer.PEAK_BYTES_PER_ENTRY)
        self.seed = seed

    def index_file(
        self,
        corpus_file: str,
        output_dir: str,
        stop_after: Optional[int] = None,
        min_length: Optional[int] = None,
        max_length: Optional[int] = None,
    ) -> List[str]:
        """Index documents from a corpus file and save index shards to output_dir.

        Reads the corpus, computes winnowed fingerprints for every document, and
        periodically flushes the accumulated entries as a shard directory
        (output_dir/shard-NNNNNN).  Each shard is a complete DiskBasedDoubleIndex;
        shards can then be merged into a single index with Merger.merge().

        Args:
            corpus_file: Path to the corpus (.jsonl, .jsonl.gz, or .jsonl.zst).  Each
                line must be a JSON object with at least an "id" field (unique document
                identifier) and a "text" field (document content).
            output_dir: Directory where the shard directories will be created.
            stop_after: If set, stop after this many documents (useful for testing).
            min_length: If set, only index documents with at least this many characters.
            max_length: If set, only index documents with at most this many characters.

        Returns:
            List of paths to the saved shard directories.
        """
        if not os.path.isfile(corpus_file):
            raise ValueError(f"Provided file {corpus_file} does not exist or is not a file")
        if stop_after is not None and stop_after < 0:
            raise ValueError("stop_after must be nonnegative")

        if corpus_file.endswith((".jsonl", ".jsonl.gz")):
            stream = utils.stream_jsonl(corpus_file, min_length=min_length, max_length=max_length)
        elif corpus_file.endswith(".jsonl.zst"):
            stream = utils.stream_json_zst(corpus_file, min_length=min_length, max_length=max_length)
        else:
            raise ValueError(
                "Unsupported file format. Please provide a .jsonl, .jsonl.gz, or .jsonl.zst file."
            )
        print("Indexing documents from", corpus_file)

        if os.path.exists(output_dir) and not os.path.isdir(output_dir):
            raise ValueError(f"Output path {output_dir} exists and is not a directory")
        os.makedirs(output_dir, exist_ok=True)
        print("Index shards will be saved to", output_dir)
        print(
            f"Indexing with {self.n_workers} processes, flushing every "
            f"{self.max_entries:,} entries...", flush=True,
        )

        meta = self.winnower.to_metadata()
        shard_dirs: List[str] = []
        buffer = ShardBuffer(meta, np.random.default_rng([self.seed, 0]))

        def flush():
            path = os.path.join(output_dir, f"shard-{len(shard_dirs):06d}")
            buffer.save(path)
            shard_dirs.append(path)

        batch_results = self._get_batched_fingerprints(stream, stop_after)
        total_count = 0
        with closing(stream), closing(batch_results):
            for batch_result in batch_results:
                for doc_id, (fps, positions) in batch_result.items():
                    if not buffer.add_fingerprints(doc_id, fps, positions):
                        print(f"Skipping duplicate document id {doc_id!r}", flush=True)
                        continue
                    total_count += 1

                    if total_count % 100_000 == 0:
                        print(f"Processed {total_count:,} documents... (nb of entries: {buffer.size:,})", flush=True)

                    if buffer.size >= self.max_entries:
                        flush()
                        buffer = ShardBuffer(meta, np.random.default_rng([self.seed, len(shard_dirs)]))

        if buffer.doc_count > 0:
            flush()

        return shard_dirs

    def _get_batched_fingerprints(
        self, stream: Any, stop_after: Optional[int]
    ) -> Iterator[Dict[str, Tuple[np.ndarray, np.ndarray]]]:
        """Yield batches of {doc_id: (fingerprints, positions)} from the stream.

        With more than one process, the fingerprinting runs in a pool of worker
        processes while the parent keeps reading; a bounded number of batches is in
        flight at any time.
        """
        batch_winnower = self.winnower.get_winnowed_fingerprints_batch
        batches = utils.generate_batches(stream, stop_after)
        if self.n_workers == 1:
            for batch in batches:
                yield batch_winnower(batch)
            return
        n_extractors = self.n_workers - 1
        # Spawned workers (not forked: the parent may hold numpy threads).  The
        # corpus generator stays in the parent, since it cannot be pickled.
        pool = ProcessPoolExecutor(n_extractors, mp_context=mp.get_context("spawn"))
        try:
            pending: deque = deque()
            for batch in batches:
                if len(pending) >= n_extractors:
                    yield pending.popleft().result()
                pending.append(pool.submit(batch_winnower, batch))
            while pending:
                yield pending.popleft().result()
        except BrokenProcessPool as e:
            raise RuntimeError(
                "A fingerprinting worker died unexpectedly (most likely killed by the kernel for "
                "running out of memory): lower n_workers or raise the job's memory limit."
            ) from e
        finally:
            pool.shutdown(wait=True, cancel_futures=True)


class ShardBuffer:
    """Accumulates (fingerprint, doc_id, position) triples in a flat numpy structured
    array (16 bytes per entry) and writes them out as an index shard directory.

    Optimised for fast insertion; querying is left to DiskBasedDoubleIndex, which
    can open the saved shard directly.
    """

    _DTYPE = np.dtype([("fp", np.uint64), ("doc", np.uint32), ("pos", np.uint32)])
    _CHUNK = 10_000_000  # grow in 10 M-entry (~160 MB) steps
    # Peak heap bytes per buffered entry, reached in save(): 16 B entry + 16 B copy
    # in doc id order + 8 B sort index + 8 B sorted fingerprints + 4 B sorted docs
    # + 4 B fingerprint ids + 8 B forward entries + 4 B inverse docs + flags, rounded
    # up for the doc-id table and the transient copy made when the buffer grows.
    PEAK_BYTES_PER_ENTRY = 96

    def __init__(self, meta: Dict[str, Any], rng: Optional[np.random.Generator] = None):
        """``rng`` draws the pseudo-random doc ids (default: a fresh unseeded generator)."""
        self.meta = winnower.Winnower.from_metadata(meta).to_metadata()
        self.rng = rng if rng is not None else np.random.default_rng()
        self.doc_id_map: Dict[str, int] = {}
        self.to_external: List[str] = []
        self.entries: np.ndarray = np.empty(self._CHUNK, dtype=self._DTYPE)
        self.size: int = 0  # number of valid entries

    def add_fingerprints(self, doc_id: str, fps: np.ndarray, positions: np.ndarray) -> bool:
        """Append the fingerprints of a document, given as the parallel arrays
        ``(fps, positions)`` of ``Winnower.get_winnowed_fingerprints``, in position order.

        A document id already in the buffer is skipped (the first occurrence wins),
        since the forward index needs the entries of a document to be contiguous.
        Returns whether the document was added.
        """
        if doc_id in self.doc_id_map:
            return False
        int_id = len(self.to_external)
        self.doc_id_map[doc_id] = int_id
        self.to_external.append(doc_id)

        n = len(fps)
        if self.size + n > len(self.entries):
            extra = max(self._CHUNK, n)
            new_buf = np.empty(self.size + extra, dtype=self._DTYPE)
            new_buf[: self.size] = self.entries[: self.size]
            self.entries = new_buf  # old buffer freed when refcount drops to 0

        # Slice-assign the whole document at once.
        end = self.size + n
        chunk = self.entries[self.size : end]
        chunk["fp"] = fps
        chunk["doc"] = int_id
        chunk["pos"] = positions
        self.size = end
        return True

    @property
    def doc_count(self) -> int:
        """Number of unique documents buffered so far."""
        return len(self.to_external)

    def save(self, index_dir: str) -> None:
        """Write the buffered entries as an index shard directory."""
        print(f"Exporting shard to {index_dir}...", end="", flush=True)
        n_docs = len(self.to_external)

        # Pseudo-random doc ids: document i of insertion order becomes doc perm[i].
        # The entries are regrouped by doc id (a stable sort keeps position order
        # within a document); from here on, "doc" means the final doc id.
        perm = self.rng.permutation(n_docs).astype(np.uint32)
        doc_names = [self.to_external[i] for i in np.argsort(perm)]
        docs = perm[self.entries["doc"][: self.size]]
        view = self.entries[: self.size][np.argsort(docs, kind="stable")]
        view["doc"] = np.sort(docs)
        del docs

        # Forward index: the entries are now grouped by doc id, in increasing order,
        # and in position order within a document.  Only the fingerprint ids remain
        # to be computed.
        forward_bounds = np.zeros(n_docs + 1, dtype=np.uint64)
        np.cumsum(np.bincount(view["doc"], minlength=n_docs), out=forward_bounds[1:])

        # One stable sort by fingerprint: it yields the sorted vocabulary, the
        # fingerprint id of every entry, and the inverse lists (whose doc ids are
        # sorted because the sort is stable and the entries are in doc id order).
        order = np.argsort(view["fp"], kind="stable")
        sorted_fp = view["fp"][order]
        sorted_doc = view["doc"][order]
        is_new_fp = np.ones(len(sorted_fp), dtype=bool)
        is_new_fp[1:] = sorted_fp[1:] != sorted_fp[:-1]
        fingerprints = sorted_fp[is_new_fp]
        sorted_fp_ids = (np.cumsum(is_new_fp) - 1).astype(indexes.FP_ID_DTYPE)

        forward_entries = np.empty(len(view), dtype=indexes.FORWARD_DTYPE)
        forward_entries["fp"][order] = sorted_fp_ids  # scatter back to doc id order
        forward_entries["position"] = view["pos"]

        # A fingerprint occurring several times in a document is one inverse entry.
        keep = is_new_fp.copy()
        keep[1:] |= sorted_doc[1:] != sorted_doc[:-1]
        inverse_docs = sorted_doc[keep]
        inverse_bounds = np.zeros(len(fingerprints) + 1, dtype=np.uint64)
        np.cumsum(np.bincount(sorted_fp_ids[keep], minlength=len(fingerprints)), out=inverse_bounds[1:])

        DiskBasedDoubleIndex.save(
            index_dir, self.meta, doc_names, fingerprints,
            forward_bounds, forward_entries, inverse_bounds, inverse_docs,
        )
        print("Done.")


#####################################################
# STEP 2: MERGE SHARDS INTO A SINGLE INDEX
#####################################################

# Peak heap bytes per entry of a range inside a worker: the gathered entries (8-12 B),
# the sort key of every entry (8-12 B), the sort order (8 B) and the sorted copies,
# plus the sort's temporaries.  The value below leaves headroom for the interpreter
# and for ranges that come out larger than planned.
_BYTES_PER_ENTRY = 80


class Merger:
    """Merges index directories into one, with fixed resource limits.

    Args:
        n_workers: Number of worker processes (default: the CPUs available to this
            process).
        max_memory_gb: Memory budget shared by the workers.  It only determines how
            many fingerprint and doc ranges the merge is split into; a smaller
            budget means more, smaller ranges (default: 80% of the memory currently
            available).
    """

    def __init__(self, n_workers: Optional[int] = None, max_memory_gb: Optional[float] = None):
        self.n_workers, self.max_memory_gb = _resolve_resources(n_workers, max_memory_gb)

    def merge_dir(self, shards_dir: str, output_dir: str) -> None:
        """Merge every index found in shards_dir (subdirectories containing a
        meta.json, in sorted order) into a single index in output_dir."""
        self.merge(_find_indexes(shards_dir), output_dir)

    def merge(self, index_dirs: List[str], output_dir: str) -> None:
        """Merge several index directories into one.

        The inputs can be shards produced by Indexer.index_file() or any
        DiskBasedDoubleIndex directory, including the output of a previous merge.
        Document ids are assumed to be unique across the inputs: no deduplication is
        performed.
        """
        if not index_dirs:
            raise ValueError("At least one index directory must be provided")
        print(f"Merging {len(index_dirs)} indexes into {output_dir}")

        meta = _common_meta(index_dirs)
        os.makedirs(output_dir, exist_ok=True)
        parts_dir = os.path.join(output_dir, "_parts")
        os.makedirs(parts_dir, exist_ok=True)

        # Doc ids: the inputs are interleaved (see _interleave), so a merged doc id
        # range is a contiguous local range of every input.  The per-input tables
        # local doc id -> merged doc id are the doc counterpart of the fingerprint
        # translation tables written in pass 2.
        n_input_docs = [_npy_length(os.path.join(d, indexes.DOC_NAME_OFFSETS_FILE)) - 1 for d in index_dirs]
        n_docs = sum(n_input_docs)
        if n_docs >= 2**32:
            raise ValueError("Merged index would exceed the 32-bit document id limit")
        doc_map_paths = [os.path.join(parts_dir, f"docs-{s:05d}.npy") for s in range(len(index_dirs))]
        doc_maps = _interleave(n_input_docs)
        for path, doc_map in zip(doc_map_paths, doc_maps):
            np.save(path, doc_map)
        _merge_doc_names(index_dirs, output_dir, doc_maps)
        del doc_maps

        # Sizes come from the .npy headers.
        n_inverse = [_npy_length(os.path.join(d, indexes.INVERSE_DOCS_FILE)) for d in index_dirs]
        n_forward = [_npy_length(os.path.join(d, indexes.FORWARD_ENTRIES_FILE)) for d in index_dirs]
        n_input_fps = [_npy_length(os.path.join(d, indexes.FINGERPRINTS_FILE)) for d in index_dirs]
        total_inverse, total_forward = sum(n_inverse), sum(n_forward)

        # Pass 1: distinct fingerprints per range, hence the merged id of each range's first one.
        bounds = self._partition_bounds(index_dirs, total_inverse)
        ranges = list(zip(bounds[:-1], bounds[1:]))
        print(f"Counting fingerprints of {len(ranges)} ranges with {self.n_workers} workers...", flush=True)
        counts = self._run(_count_range, [(index_dirs, lo, hi) for lo, hi in ranges], "ranges")
        fp_bases = np.concatenate(([0], np.cumsum(counts))).tolist()
        n_fps = fp_bases[-1]
        if n_fps >= 2**32:
            raise ValueError("Merged index would exceed the 32-bit fingerprint id limit")

        # Preallocate the outputs; workers fill disjoint slices in place.
        out = {
            indexes.FINGERPRINTS_FILE: (np.uint64, n_fps),
            indexes.INVERSE_BOUNDS_FILE: (indexes.BOUNDS_DTYPE, n_fps + 1),
            indexes.INVERSE_DOCS_FILE: (indexes.DOC_ID_DTYPE, total_inverse),
            indexes.FORWARD_BOUNDS_FILE: (indexes.BOUNDS_DTYPE, n_docs + 1),
            indexes.FORWARD_ENTRIES_FILE: (indexes.FORWARD_DTYPE, total_forward),
        }
        for name, (dtype, n) in out.items():
            np.lib.format.open_memmap(os.path.join(output_dir, name), mode="w+", dtype=dtype, shape=(n,))
        remap_paths = [os.path.join(parts_dir, f"remap-{s:05d}.npy") for s in range(len(index_dirs))]
        for path, n in zip(remap_paths, n_input_fps):
            np.lib.format.open_memmap(path, mode="w+", dtype=indexes.FP_ID_DTYPE, shape=(n,))

        # Pass 2: merged fingerprints, inverse lists and id translation tables, per range.
        print(f"Merging {len(ranges)} fingerprint ranges with {self.n_workers} workers...", flush=True)
        tasks = [
            (index_dirs, doc_map_paths, remap_paths, output_dir, lo, hi, fp_base)
            for (lo, hi), fp_base in zip(ranges, fp_bases)
        ]
        merged = self._run(_merge_range, tasks, "ranges")
        if sum(n for n, _ in merged) != n_fps or sum(n for _, n in merged) != total_inverse:
            raise RuntimeError("Merged fingerprint or inverse entry counts do not match the inputs")
        _write_at(os.path.join(output_dir, indexes.INVERSE_BOUNDS_FILE), n_fps,
                  np.array([total_inverse], dtype=indexes.BOUNDS_DTYPE))

        # Pass 3: forward index, by merged doc id range.  Doc ids are shuffled, so
        # equal-width ranges hold about equal numbers of entries.
        n_parts = max(self.n_workers, -(-total_forward // self._entries_per_part()))
        doc_bounds = np.linspace(0, n_docs, min(n_parts, max(n_docs, 1)) + 1).astype(np.int64).tolist()
        doc_ranges = list(zip(doc_bounds[:-1], doc_bounds[1:]))
        print(f"Merging the forward index in {len(doc_ranges)} doc ranges with {self.n_workers} workers...", flush=True)
        tasks = [
            (index_dirs, doc_map_paths, remap_paths, output_dir, lo, hi) for lo, hi in doc_ranges
        ]
        merged = self._run(_merge_doc_range, tasks, "ranges")
        if sum(n for n, _ in merged) != n_docs or sum(n for _, n in merged) != total_forward:
            raise RuntimeError("Merged document or forward entry counts do not match the inputs")
        _write_at(os.path.join(output_dir, indexes.FORWARD_BOUNDS_FILE), n_docs,
                  np.array([total_forward], dtype=indexes.BOUNDS_DTYPE))

        write_fingerprint_blocks(output_dir)
        shutil.rmtree(parts_dir)
        # meta.json is written last: its presence marks a complete index directory.
        with open(os.path.join(output_dir, indexes.META_FILE), "w", encoding="utf-8") as f:
            json.dump(meta, f)
        print(
            f"Merged index: {n_docs:,} documents, {n_fps:,} unique fingerprints, "
            f"{total_forward:,} forward entries, {total_inverse:,} inverse entries. Done."
        )

    def _run(self, fn, tasks: list, unit: str) -> list:
        """Run fn over the tasks in a process pool; results in task order."""
        results = [None] * len(tasks)
        progress = _Progress(len(tasks), unit)
        # A ProcessPoolExecutor (unlike multiprocessing.Pool) fails every pending task
        # when a worker is killed, e.g. by the OOM killer of a SLURM job, instead of
        # silently replacing the worker and waiting forever for the lost task.
        pool = ProcessPoolExecutor(self.n_workers, mp_context=mp.get_context("spawn"))
        try:
            pending = {pool.submit(fn, task): k for k, task in enumerate(tasks)}
            while pending:
                done, _ = wait(pending, timeout=progress.seconds_to_next_report(), return_when=FIRST_COMPLETED)
                for future in done:
                    results[pending.pop(future)] = future.result()  # re-raises a worker's exception
                progress.update(len(done))
        except BrokenProcessPool as e:
            raise RuntimeError(
                "A merge worker died unexpectedly (most likely killed by the kernel for "
                "running out of memory): lower n_workers or raise the job's memory limit."
            ) from e
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        return results

    def _entries_per_part(self) -> int:
        """Entries one worker may hold at once, from its share of the memory budget."""
        return max(1, int(self.max_memory_gb * 2**30 / self.n_workers / _BYTES_PER_ENTRY))

    def _partition_bounds(self, index_dirs: List[str], total_entries: int) -> List[int]:
        """Split the 64-bit fingerprint space into ranges of about equal inverse entry counts.

        The number of ranges is the larger of n_workers (so every worker has a job)
        and the count needed for one range's entries to fit the per-worker share of
        the memory budget.  Fingerprints are far from uniform (winnowing keeps the
        smallest of each window), so the bounds are approximate entry-count quantiles:
        every input contributes the fingerprints found at evenly spaced entry ranks
        (100 per range), each standing for that many entries; the bounds are read off
        the sorted, weighted samples.  Returns strictly increasing boundaries from 0 to
        2**64, normally n_parts + 1 of them.
        """
        n_parts = max(self.n_workers, -(-total_entries // self._entries_per_part()))
        samples, weights = [], []
        for index_dir in index_dirs:
            fingerprints = np.load(os.path.join(index_dir, indexes.FINGERPRINTS_FILE), mmap_mode="r")
            inverse_bounds = np.load(os.path.join(index_dir, indexes.INVERSE_BOUNDS_FILE), mmap_mode="r")
            n = int(inverse_bounds[-1])
            if n:  # fingerprint of the entry at each sampled rank
                ranks = np.linspace(0, n, 100 * n_parts, endpoint=False).astype(np.uint64)
                at = np.searchsorted(inverse_bounds, ranks, side="right") - 1
                samples.append(fingerprints[at])
                weights.append(np.full(len(at), n / len(at)))
        if not samples:
            return [0, 2**64]
        samples, weights = np.concatenate(samples), np.concatenate(weights)
        order = np.argsort(samples)
        cumulative = np.cumsum(weights[order])
        targets = np.arange(1, n_parts) * (total_entries / n_parts)
        cuts = samples[order][np.minimum(np.searchsorted(cumulative, targets), len(order) - 1)]
        bounds = [0, *sorted(set(cuts.tolist()) - {0}), 2**64]
        print(
            f"Splitting {total_entries:,} inverse entries into {len(bounds) - 1} fingerprint ranges "
            f"(~{total_entries // n_parts:,} entries, ~{total_entries / n_parts * _BYTES_PER_ENTRY / 2**30:.1f} GB per worker)"
        )
        return bounds


class _Progress:
    """Timestamped progress lines for a pool of parallel tasks, at most one a minute."""

    def __init__(self, total: int, unit: str, every: float = 60.0):
        self.total, self.unit, self.every = total, unit, every
        self.done = 0
        self.start = self.last_print = time.monotonic()

    def seconds_to_next_report(self) -> float:
        return max(0.0, self.every - (time.monotonic() - self.last_print))

    def update(self, n_done: int) -> None:
        """Record finished items; print when the interval has elapsed or all are done."""
        self.done += n_done
        if self.seconds_to_next_report() == 0 or self.done == self.total:
            self.last_print = time.monotonic()
            elapsed = int(self.last_print - self.start)
            print(
                f"[{time.strftime('%H:%M:%S')}] {self.done}/{self.total} {self.unit} done, "
                f"elapsed {elapsed // 3600}:{elapsed // 60 % 60:02d}:{elapsed % 60:02d}",
                flush=True,
            )


def _common_meta(index_dirs: List[str]) -> Dict[str, Any]:
    """Return the fingerprint parameters shared by all inputs, raising if they differ."""
    meta = None
    for index_dir in index_dirs:
        with open(os.path.join(index_dir, indexes.META_FILE), "r", encoding="utf-8") as f:
            source_meta = winnower.Winnower.from_metadata(json.load(f)).to_metadata()
        if meta is not None and source_meta != meta:
            raise ValueError(f"Incompatible fingerprint metadata in {index_dir}")
        meta = source_meta
    return meta


def _interleave(counts: Sequence[int]) -> List[np.ndarray]:
    """Assign merged doc ids to the documents of several inputs by interleaving them
    proportionally: the document of local rank l out of n in an input gets a merged
    rank close to l / n of the total, ties broken by input order.

    Returns, for each input, the increasing array ``local doc id -> merged doc id``.
    Within an input the local order is preserved, so any merged doc id range is a
    contiguous local range of every input, and local ids being pseudo-random (see
    ShardBuffer.save), merged ids are too.
    """
    keys = np.concatenate([(np.arange(n) + 0.5) / n for n in counts]) if sum(counts) else np.zeros(0)
    merged = np.empty(len(keys), dtype=indexes.DOC_ID_DTYPE)
    merged[np.argsort(keys, kind="stable")] = np.arange(len(keys), dtype=indexes.DOC_ID_DTYPE)
    starts = np.concatenate(([0], np.cumsum(counts))).tolist()
    return [merged[a:b] for a, b in zip(starts, starts[1:])]


def _merge_doc_names(index_dirs: List[str], output_dir: str, doc_maps: List[np.ndarray]) -> None:
    """Write the document name table of the merged index, where the document of
    local id i in input s has merged id doc_maps[s][i]."""
    names: List[Optional[bytes]] = [None] * sum(len(m) for m in doc_maps)
    for index_dir, doc_map in zip(index_dirs, doc_maps):
        offsets = np.load(os.path.join(index_dir, indexes.DOC_NAME_OFFSETS_FILE), mmap_mode="r")
        raw = np.load(os.path.join(index_dir, indexes.DOC_NAME_BYTES_FILE), mmap_mode="r").tobytes()
        bounds = offsets.tolist()
        for merged_id, start, end in zip(doc_map.tolist(), bounds, bounds[1:]):
            names[merged_id] = raw[start:end]
    indexes.write_doc_names(output_dir, [name.decode("utf-8") for name in names])
    print(f"Merged document table: {len(names):,} documents.")


def _locate_range(index_dir: str, lo: int, hi: int) -> Tuple[np.ndarray, int, int, int]:
    """Locate the fingerprints of one input lying in [lo, hi).

    Returns their sorted array (a view on the memory-mapped file), the fingerprint id
    of the first one, and the inverse entry range [start, end) they cover.
    """
    fingerprints = np.load(os.path.join(index_dir, indexes.FINGERPRINTS_FILE), mmap_mode="r")
    inverse_bounds = np.load(os.path.join(index_dir, indexes.INVERSE_BOUNDS_FILE), mmap_mode="r")
    i = int(np.searchsorted(fingerprints, np.uint64(lo)))
    j = len(fingerprints) if hi >= 2**64 else int(np.searchsorted(fingerprints, np.uint64(hi)))
    return fingerprints[i:j], i, int(inverse_bounds[i]), int(inverse_bounds[j])


def _count_range(task) -> int:
    """Pool job: number of distinct fingerprints in [lo, hi) across the inputs."""
    index_dirs, lo, hi = task
    slices = [np.asarray(_locate_range(d, lo, hi)[0]) for d in index_dirs]
    return len(np.unique(np.concatenate(slices))) if slices else 0


def _merge_range(task) -> Tuple[int, int]:
    """Pool job: merge the fingerprint range [lo, hi) of every input, writing in place
    the merged fingerprints (from id fp_base on), their inverse lists, and each
    input's id translation table for that range.  Returns the range's number of
    unique fingerprints and of inverse entries."""
    index_dirs, doc_map_paths, remap_paths, output_dir, lo, hi, fp_base = task
    located = [_locate_range(d, lo, hi) for d in index_dirs]
    # Merged inverse entries are ordered by fingerprint, so those of this range
    # start after every input's entries of smaller fingerprints.
    entry_start = sum(start for _, _, start, _ in located)

    # Gather (fingerprint, merged doc id) of every inverse entry.
    fps, docs = [], []
    for index_dir, doc_map_path, (input_fps, first_id, start, end) in zip(index_dirs, doc_map_paths, located):
        if end > start:
            inverse_bounds = np.load(os.path.join(index_dir, indexes.INVERSE_BOUNDS_FILE), mmap_mode="r")
            inverse_docs = np.load(os.path.join(index_dir, indexes.INVERSE_DOCS_FILE), mmap_mode="r")
            doc_map = np.load(doc_map_path, mmap_mode="r")
            # int64: np.repeat refuses uint64 counts under numpy's "safe" casting.
            lengths = np.diff(inverse_bounds[first_id : first_id + len(input_fps) + 1]).astype(np.int64)
            fps.append(np.repeat(np.asarray(input_fps), lengths))
            docs.append(doc_map[np.asarray(inverse_docs[start:end])])
    if not fps:
        return 0, 0
    fps, docs = np.concatenate(fps), np.concatenate(docs)

    # Sort by (fingerprint, doc id): inverse lists are sorted, and the inputs are
    # interleaved so the merged ids of one list come from several inputs.
    order = np.lexsort((docs, fps))
    fps, docs = fps[order], docs[order]
    del order
    is_first = np.ones(len(fps), dtype=bool)
    is_first[1:] = fps[1:] != fps[:-1]
    first = np.flatnonzero(is_first)
    unique_fps = fps[first]

    _write_at(os.path.join(output_dir, indexes.FINGERPRINTS_FILE), fp_base, unique_fps)
    _write_at(os.path.join(output_dir, indexes.INVERSE_BOUNDS_FILE), fp_base,
              (entry_start + first).astype(indexes.BOUNDS_DTYPE))
    _write_at(os.path.join(output_dir, indexes.INVERSE_DOCS_FILE), entry_start, docs)
    for remap_path, (input_fps, first_id, _, _) in zip(remap_paths, located):
        if len(input_fps):
            merged_ids = fp_base + np.searchsorted(unique_fps, np.asarray(input_fps))
            _write_at(remap_path, first_id, merged_ids.astype(indexes.FP_ID_DTYPE), sync=False)
    return len(unique_fps), len(docs)


def _merge_doc_range(task) -> Tuple[int, int]:
    """Pool job: merge the forward index of the merged doc id range [lo, hi), writing
    in place its entries (fingerprint ids translated) and its bounds.  Returns the
    range's number of documents and of forward entries."""
    index_dirs, doc_map_paths, remap_paths, output_dir, lo, hi = task

    # In every input, the documents of the range are the contiguous local range
    # [a, b); merged forward entries are ordered by doc id, so the entries of this
    # range start after every input's entries of smaller merged ids.
    entry_start = 0
    merged_ids, lengths, entries = [], [], []
    for index_dir, doc_map_path, remap_path in zip(index_dirs, doc_map_paths, remap_paths):
        doc_map = np.load(doc_map_path, mmap_mode="r")
        a, b = np.searchsorted(doc_map, [lo, hi]).tolist()
        bounds = np.load(os.path.join(index_dir, indexes.FORWARD_BOUNDS_FILE), mmap_mode="r")
        entry_start += int(bounds[a])
        if b > a:
            local_bounds = np.asarray(bounds[a : b + 1]).astype(np.int64)
            forward = np.load(os.path.join(index_dir, indexes.FORWARD_ENTRIES_FILE), mmap_mode="r")
            chunk = np.array(forward[local_bounds[0] : local_bounds[-1]])
            chunk["fp"] = np.load(remap_path, mmap_mode="r")[chunk["fp"]]
            merged_ids.append(np.asarray(doc_map[a:b]))
            lengths.append(np.diff(local_bounds))
            entries.append(chunk)
    if not merged_ids:
        return 0, 0
    merged_ids, lengths, entries = map(np.concatenate, (merged_ids, lengths, entries))

    # Order the documents by merged id and reorder their entries accordingly: the
    # entries of the document at gathered position d are entries[starts[d] : starts[d] + lengths[d]].
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    order = np.argsort(merged_ids)
    lengths, starts = lengths[order], starts[order]
    out_starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    # Entry k of the output comes from starts[d] + (k - out_starts[d]) for its doc d.
    source = np.repeat(starts - out_starts, lengths) + np.arange(len(entries))
    entries = entries[source]

    _write_at(os.path.join(output_dir, indexes.FORWARD_ENTRIES_FILE), entry_start, entries)
    _write_at(os.path.join(output_dir, indexes.FORWARD_BOUNDS_FILE), lo,
              (entry_start + out_starts).astype(indexes.BOUNDS_DTYPE))
    return len(order), len(entries)


def _npy_length(path: str) -> int:
    """Number of entries of a 1-d .npy file (only the header is read)."""
    return np.load(path, mmap_mode="r").shape[0]


def _write_at(path: str, start: int, array: np.ndarray, sync: bool = True) -> None:
    """Write array over entries [start, start + len(array)) of a 1-d .npy file.

    With ``sync``, the file is written back and its page cache dropped at once: the
    cache counts against the memory limit of a SLURM job (cgroup), so the gigabytes
    streamed through a merge must not be left cached, or they compete with the
    workers.  Small writes (the translation tables) skip this.
    """
    if not len(array):
        return
    target = np.load(path, mmap_mode="r")  # for the header size and a sanity check
    if array.dtype != target.dtype or start + len(array) > len(target):
        raise ValueError(f"Cannot write {len(array)} {array.dtype} entries at {start} of {path}")
    data_offset = target.offset
    del target
    with open(path, "r+b") as f:
        f.seek(data_offset + start * array.dtype.itemsize)
        np.ascontiguousarray(array).tofile(f)
        if sync:
            f.flush()
            os.fsync(f.fileno())
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def compute_fingerprint_blocks(
    fingerprints: np.ndarray, block: int = indexes.FINGERPRINT_BLOCK
) -> np.ndarray:
    """Return ``fingerprints[::block]``, the top level of the two-level fingerprint
    lookup (indexes._TwoLevelSearch).

    Reads the (possibly memory-mapped) array in large sequential chunks: a strided
    ``fingerprints[::block]`` on a memmap would instead fault in every page one at a
    time, which takes minutes on a network filesystem.
    """
    chunk = block * (1 << 15)  # ~128 MiB of uint64 for the default block size
    parts = [
        np.asarray(fingerprints[i : i + chunk])[::block]
        for i in range(0, len(fingerprints), chunk)
    ]
    if not parts:
        return np.zeros(0, dtype=np.uint64)
    return np.ascontiguousarray(np.concatenate(parts))


def write_fingerprint_blocks(index_dir: str) -> None:
    """Derive fingerprint_blocks.npy from fingerprints.npy in index_dir.

    Also the way to repair an index directory that lacks the file.
    """
    fingerprints = np.load(os.path.join(index_dir, indexes.FINGERPRINTS_FILE), mmap_mode="r")
    np.save(
        os.path.join(index_dir, indexes.FINGERPRINT_BLOCKS_FILE),
        compute_fingerprint_blocks(fingerprints),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and merge double fingerprint indexes.")
    subparsers = parser.add_subparsers(dest="task", required=True)

    index_parser = subparsers.add_parser("index", help="Build an index from a corpus file")
    index_parser.add_argument("corpus_file", help="Corpus file (.jsonl, .jsonl.gz or .jsonl.zst)")
    index_parser.add_argument("index_dir", help="Directory of the resulting index")
    index_parser.add_argument("--length", type=int, default=4, help="k-gram length (default: 4)")
    index_parser.add_argument("--window_size", type=int, default=6, help="Winnowing window size (default: 6)")
    index_parser.add_argument("--stop_after", type=int, default=None, help="Index only this many documents")
    index_parser.add_argument("--delete_existing", action="store_true", help="Replace an existing index")
    index_parser.add_argument("--seed", type=int, default=0, help="Seed of the pseudo-random doc ids (default: 0)")

    merge_parser = subparsers.add_parser("merge", help="Merge the indexes found in a directory into one")
    merge_parser.add_argument("indexes_dir", help="Directory whose subdirectories are the indexes to merge")
    merge_parser.add_argument("output_dir", help="Directory of the merged index")
    merge_parser.add_argument("--delete_existing", action="store_true", help="Replace an existing index")

    for p in (index_parser, merge_parser):
        p.add_argument(
            "--n_workers", type=int, default=None,
            help="Number of worker processes (default: the CPUs available to the process)",
        )
        p.add_argument(
            "--max_memory_gb", type=float, default=None,
            help="Memory budget in GB (default: 80%% of the available memory; set it inside SLURM jobs)",
        )

    args = parser.parse_args()
    if args.task == "index":
        build_index(
            args.corpus_file, args.index_dir, args.length, args.window_size, args.n_workers,
            args.max_memory_gb, args.stop_after, args.delete_existing, seed=args.seed,
        )
    else:
        merge_indexes(
            args.indexes_dir, args.output_dir, args.n_workers, args.max_memory_gb, args.delete_existing
        )
