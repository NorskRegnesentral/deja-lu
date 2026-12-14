"""Building forward fingerprint indexes (see indexes.py for what an index holds).

Three steps turn corpus files into the compact index the clustering reads; each can
be driven separately, e.g. one job per corpus file on a cluster and one merge.  The
intermediate indexes keep every fingerprint (``min_df = 1``: *partial* indexes, which
can be merged); the last step drops the singletons (``min_df = 2``: the *final*,
compact index, which cannot be merged further).

1. **Shards** (``Indexer.index_file``).  The documents of a corpus file are
   tokenised and winnowed; their (fingerprint, character offset) pairs accumulate in a
   ``ShardBuffer`` and are written as a shard whenever the memory budget is
   reached.  A shard is a complete partial index: sorting its entries by
   fingerprint gives the hash table, and since the entries of a fingerprint come
   out in doc id order, its document frequency and posting head as well.  Doc ids
   are the ranks of the document names in hash order (``indexes.doc_name_order``):
   pseudo-random, and a function of the names alone.  The shard also records where
   every document's JSONL line is in the corpus file (byte offset and length in the
   decompressed file), so that the text can be read back later.

2. **Merge** (``Merger.merge``).  Several partial indexes become one.  Merged doc
   ids are again the ranks of all the names in hash order, which keeps every
   input's local order (the local id -> merged id table of an input is increasing)
   and makes any merged doc id range a contiguous local range of every input.
   Document frequencies add up across inputs (their documents are disjoint), and
   since the local order is preserved, the merged head of a fingerprint is among
   the mapped heads of the inputs: the merge never recomputes them from the
   entries.  The 64-bit hash space is cut into ranges holding about equal numbers
   of fingerprints, and the merge takes three parallel passes over preallocated
   output files: count the distinct fingerprints and head entries of every range
   (which fixes where each range starts in the output); write each range's
   fingerprints, df and heads, plus a translation table from every input's ids to
   the merged ones; write each merged doc id range's forward entries, ids
   translated.

3. **Finalisation** (``Finaliser.finalise``).  One partial index becomes the final
   one: the fingerprints found in a single document are dropped and the rest keep
   their order, so a new id is a rank among the shared fingerprints.  The id range
   is cut into chunks; a first pass counts the shared fingerprints of every chunk
   (which fixes where each chunk starts in the output), a second pass writes each
   chunk's shared fingerprints, df and heads at their new ids and a translation
   table; the forward entries are then translated and filtered by doc id range
   into part files, and the parts copied into place once every range's size is
   known.  The hash table (``fingerprints.npy``, ``fingerprint_blocks.npy``) is only
   needed to look hashes up, which the clustering never does; ``fingerprint_hashes=False``
   leaves it out of the final index.

``build_index`` and ``merge_indexes`` chain the steps; ``compact_index=False`` stops
them at the partial index, for the per-file indexes of a corpus that are merged later.
"""

import argparse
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

from . import indexes, seekable, utils, winnower
from .indexes import MAX_POSITION, NO_FP, ForwardIndex

PARTIAL_SUBDIR = "partial"  # where build_index / merge_indexes keep the partial index they finalise


def build_index(
    corpus_file: str,
    index_dir: str,
    length: int = 4,
    window_size: int = 8,
    n_workers: Optional[int] = None,
    max_memory_gb: Optional[float] = None,
    stop_after: Optional[int] = None,
    delete_existing: bool = False,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
    compact_index: bool = True,
    nb_heads: int = 16,
    fingerprint_hashes: bool = True,
) -> ForwardIndex:
    """Index one corpus file into a single index directory and open it.

    The shards go to ``index_dir/shards`` and are merged into ``index_dir/partial``,
    which is then finalised into ``index_dir`` (or, with ``compact_index=False``,
    merged into ``index_dir`` directly); the intermediate directories are deleted.
    ``index_dir`` is complete once it holds a meta.json; a build interrupted later
    than the shards is resumed with ``merge_indexes(index_dir + "/shards", index_dir)``.

    Args:
        corpus_file: Path to the corpus (.jsonl, .jsonl.gz or .jsonl.zst); one JSON
            object per line with a unique "id" and a "text".
        index_dir: Directory of the resulting index.
        length: k-gram length for fingerprinting (default 4).
        window_size: Winnowing window size (default 8).
        n_workers: Number of processes (default: the CPUs available to this process).
        max_memory_gb: Memory budget, for the shard buffer and the workers
            (default: 80% of the memory currently available; set it explicitly
            inside a SLURM job or a container, whose limits are not detected).
        stop_after: If set, index only the first stop_after documents.
        delete_existing: If True, an existing index_dir is deleted first; otherwise a
            directory already holding an index raises an error.
        min_length: If set, only index documents with at least this many characters.
        max_length: If set, only index documents with at most this many characters.
        compact_index: If True (default), produce the compact index the clustering
            reads: the fingerprints found in a single document are dropped
            (``min_df = 2``), after which the index cannot be merged.  Set it to
            False for an index that is to be merged with others later, e.g. one
            file of a corpus split over several (every fingerprint kept, ``min_df = 1``).
        nb_heads: Head length K: the number of smallest doc ids kept per fingerprint
            (default 16).
        fingerprint_hashes: If False, the compact index is written without its
            fingerprint hash table (``fingerprints.npy``, ``fingerprint_blocks.npy``),
            which only the lookup of hashes needs, e.g. to query the index with text
            it has not indexed; the clustering does not.  Ignored when
            ``compact_index`` is False.
    """
    if os.path.exists(index_dir):
        if delete_existing:
            shutil.rmtree(index_dir)
        elif os.path.isfile(os.path.join(index_dir, indexes.META_FILE)):
            raise ValueError(f"{index_dir} already holds an index; pass delete_existing=True to rebuild it")
    shards_dir = os.path.join(index_dir, "shards")

    indexer = Indexer(length, window_size, n_workers, max_memory_gb, nb_heads)
    shards = indexer.index_file(corpus_file, shards_dir, stop_after, min_length=min_length, max_length=max_length)
    if not shards:
        raise ValueError(f"No documents to index in {corpus_file}")
    if not compact_index and len(shards) == 1:  # a single shard already is the partial index
        for name in os.listdir(shards[0]):
            os.replace(os.path.join(shards[0], name), os.path.join(index_dir, name))
    else:
        _merge_and_finalise(shards, index_dir, n_workers, max_memory_gb, compact_index, fingerprint_hashes)
    shutil.rmtree(shards_dir)
    return ForwardIndex(index_dir)


def merge_indexes(
    sources: Union[str, os.PathLike, Sequence[Union[str, os.PathLike]]],
    output_dir: Union[str, os.PathLike],
    n_workers: Optional[int] = None,
    max_memory_gb: Optional[float] = None,
    delete_existing: bool = False,
    compact_index: bool = True,
    fingerprint_hashes: bool = True,
) -> ForwardIndex:
    """Merge several partial indexes (``min_df = 1``) into one index and open it.

    Args:
        sources: Either a list of index directories (shards, outputs of
            build_index with ``compact_index=False`` or of a previous merge), or a
            single directory whose subdirectories holding a meta.json are merged,
            in sorted name order.
        output_dir: Directory of the merged index.
        n_workers: Number of processes (default: the CPUs available to this process).
        max_memory_gb: Memory budget shared by the workers (default: 80% of the
            memory currently available; set it explicitly inside a SLURM job or a
            container, whose limits are not detected).
        delete_existing: If True, an existing output_dir is deleted first; otherwise a
            directory already holding an index raises an error.
        compact_index: If True (default), the inputs are merged into
            ``output_dir/partial`` and finalised into ``output_dir``; otherwise the
            result is the merged partial index, which can be merged again (see
            ``build_index``).
        fingerprint_hashes: As for ``build_index``; ignored when ``compact_index`` is False.

    Document ids are assumed to be unique across the inputs: no deduplication is
    performed.  The head length is that of the inputs, which must agree.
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
    _merge_and_finalise(index_dirs, output_dir, n_workers, max_memory_gb, compact_index, fingerprint_hashes)
    return ForwardIndex(output_dir)


def finalise_index(
    partial_dir: Union[str, os.PathLike],
    output_dir: Union[str, os.PathLike],
    n_workers: Optional[int] = None,
    max_memory_gb: Optional[float] = None,
    delete_existing: bool = False,
    fingerprint_hashes: bool = True,
) -> ForwardIndex:
    """Turn a partial index (``min_df = 1``) into the compact index the clustering
    reads (``min_df = 2``), and open it (see the module docstring, step 3).
    Arguments as for ``merge_indexes``."""
    partial_dir, output_dir = os.fspath(partial_dir), os.fspath(output_dir)
    if os.path.exists(output_dir):
        if delete_existing:
            shutil.rmtree(output_dir)
        elif os.path.isfile(os.path.join(output_dir, indexes.META_FILE)):
            raise ValueError(f"{output_dir} already holds an index; pass delete_existing=True to replace it")
    Finaliser(n_workers, max_memory_gb).finalise(partial_dir, output_dir, fingerprint_hashes)
    return ForwardIndex(output_dir)


def _merge_and_finalise(
    index_dirs: List[str], output_dir: str, n_workers, max_memory_gb, compact_index: bool, fingerprint_hashes: bool = True
) -> None:
    """Merge ``index_dirs`` into ``output_dir/partial`` and finalise that into
    ``output_dir`` (a single input is finalised directly), or without
    ``compact_index`` merge them into the partial index ``output_dir``."""
    if not compact_index:
        Merger(n_workers, max_memory_gb).merge(index_dirs, output_dir)
        return
    partial_dir = os.path.join(output_dir, PARTIAL_SUBDIR)
    if len(index_dirs) == 1:
        Finaliser(n_workers, max_memory_gb).finalise(index_dirs[0], output_dir, fingerprint_hashes)
    else:
        Merger(n_workers, max_memory_gb).merge(index_dirs, partial_dir)
        Finaliser(n_workers, max_memory_gb).finalise(partial_dir, output_dir, fingerprint_hashes)
        shutil.rmtree(partial_dir)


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
# STEP 1: SHARDS
#####################################################


class Indexer:
    """Builds index shards from corpus files.

    Args:
        length: k-gram length for fingerprinting (default 4).
        window_size: Winnowing window size (default 8).
        n_workers: Process budget, including the parent that reads and inserts;
            ``n_workers - 1`` processes fingerprint (default: the CPUs available to
            this process).
        max_memory_gb: Memory budget of the shard buffer; a shard is written
            whenever the buffer would exceed it (default: 80% of the memory
            currently available).
        nb_heads: Head length K (default 16).
    """

    def __init__(
        self,
        length: int = 4,
        window_size: int = 8,
        n_workers: Optional[int] = None,
        max_memory_gb: Optional[float] = None,
        nb_heads: int = 16,
    ):
        if nb_heads < 1:
            raise ValueError("the head length must be at least 1")
        self.n_workers, self.max_memory_gb = _resolve_resources(n_workers, max_memory_gb)
        self.winnower = winnower.Winnower(length=length, window_size=window_size)
        self.max_entries = int(self.max_memory_gb * 2**30 / ShardBuffer.PEAK_BYTES_PER_ENTRY)
        self.k = nb_heads

    def index_file(
        self,
        corpus_file: str,
        output_dir: str,
        stop_after: Optional[int] = None,
        min_length: Optional[int] = None,
        max_length: Optional[int] = None,
    ) -> List[str]:
        """Index a corpus file into shards ``output_dir/shard-NNNNNN`` and return
        their paths.

        Args:
            corpus_file: Path to the corpus (.jsonl, .jsonl.gz, or .jsonl.zst): one
                JSON object per line with a unique "id" and a "text".  A compressed
                file must be in its seekable layout (``seekable.make_seekable``), so
                that the documents can be read back from the index.
            output_dir: Directory where the shard directories are created.
            stop_after: If set, stop after this many documents.
            min_length, max_length: If set, only index documents with that many
                characters at least / at most.
        """
        if not os.path.isfile(corpus_file):
            raise ValueError(f"Provided file {corpus_file} does not exist or is not a file")
        if stop_after is not None and stop_after < 0:
            raise ValueError("stop_after must be nonnegative")

        if not corpus_file.endswith((".jsonl", ".jsonl.gz", ".jsonl.zst")):
            raise ValueError("Unsupported file format. Please provide a .jsonl, .jsonl.gz, or .jsonl.zst file.")
        if seekable.seekable_format(corpus_file) is None:
            raise ValueError(
                f"{corpus_file} is not in a seekable layout, so its documents could not be read back from the "
                f"index (see deja_lu.seekable).  Convert it first, in place and verified, with\n"
                f"  python -m deja_lu.seekable {corpus_file}\n"
                f"or, for whole directories on the cluster, bash olivia/seekable.sh <directory>..."
            )
        print("Indexing documents from", corpus_file)

        if os.path.exists(output_dir) and not os.path.isdir(output_dir):
            raise ValueError(f"Output path {output_dir} exists and is not a directory")
        os.makedirs(output_dir, exist_ok=True)
        print("Index shards will be saved to", output_dir)
        print(f"Indexing with {self.n_workers} processes, flushing every {self.max_entries:,} entries...", flush=True)

        meta = self.winnower.to_metadata()
        shard_dirs: List[str] = []
        buffer = ShardBuffer(meta, self.k, corpus_file)

        def flush():
            path = os.path.join(output_dir, f"shard-{len(shard_dirs):06d}")
            buffer.save(path)
            shard_dirs.append(path)

        # The locations of the documents' lines in the corpus file stay in the parent
        # (the workers only get the texts) until their fingerprints come back.
        locations: Dict[str, Tuple[int, int]] = {}

        def stream():
            with closing(utils.stream_jsonl(corpus_file, min_length=min_length, max_length=max_length, with_locations=True)) as reader:
                for doc in reader:
                    locations[doc["id"]] = doc.pop(utils.LOCATION_KEY)
                    yield doc

        docs = stream()
        batch_results = self._get_batched_fingerprints(docs, stop_after)
        total_count = 0
        with closing(docs), closing(batch_results):
            for batch_result in batch_results:
                for doc_id, (fps, positions) in batch_result.items():
                    if not buffer.add_fingerprints(doc_id, fps, positions, locations.pop(doc_id, None)):
                        print(f"Skipping duplicate document id {doc_id!r}", flush=True)
                        continue
                    total_count += 1

                    if total_count % 100_000 == 0:
                        print(f"Processed {total_count:,} documents... (nb of entries: {buffer.size:,})", flush=True)

                    if buffer.size >= self.max_entries:
                        flush()
                        buffer = ShardBuffer(meta, self.k, corpus_file)

        if buffer.doc_count > 0:
            flush()

        return shard_dirs

    def _get_batched_fingerprints(self, stream: Any, stop_after: Optional[int]) -> Iterator[Dict[str, Tuple[np.ndarray, np.ndarray]]]:
        """Yield batches of {doc_id: (fingerprints, positions)}, fingerprinted in a
        pool of processes (a bounded number of batches in flight) while the parent
        keeps reading."""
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
    """Accumulates (fingerprint, doc, position) triples in a flat array and writes
    them out as a shard (a partial index)."""

    _DTYPE = np.dtype([("fp", np.uint64), ("doc", np.uint32), ("pos", np.uint32)])
    _CHUNK = 10_000_000  # grow in 10 M-entry (~160 MB) steps
    _DOC_CHUNK = 1_000_000  # grow the per-document locations in 1 M-document (16 MB) steps
    # Peak heap bytes per buffered entry, reached in save(): the entry, its copy in
    # doc id order, the sort index, the sorted hashes and doc ids, the fingerprint
    # ids and the packed entries, plus the transient copy made when the buffer grows.
    PEAK_BYTES_PER_ENTRY = 96

    def __init__(self, meta: Dict[str, Any], k: int = 16, corpus_file: Optional[str] = None):
        """``k`` is the head length; ``corpus_file`` the file the documents come from,
        needed to record their locations (see :meth:`add_fingerprints`)."""
        if k < 1:
            raise ValueError("the head length k must be at least 1")
        self.meta = winnower.Winnower.from_metadata(meta).to_metadata()
        self.k = k
        self.corpus_file = corpus_file
        self.doc_id_map: Dict[str, int] = {}
        self.to_external: List[str] = []
        self.locations: np.ndarray = np.empty(self._DOC_CHUNK, dtype=indexes.LOCATION_DTYPE)
        self.entries: np.ndarray = np.empty(self._CHUNK, dtype=self._DTYPE)
        self.size: int = 0  # number of valid entries

    def add_fingerprints(
        self, doc_id: str, fps: np.ndarray, positions: np.ndarray, location: Optional[Tuple[int, int]] = None
    ) -> bool:
        """Append the fingerprints of a document, as the parallel arrays
        ``(fps, positions)`` of ``Winnower.get_winnowed_fingerprints``, in position
        order, and record the ``(byte offset, byte length)`` ``location`` of its
        JSONL line in ``corpus_file`` (unknown when None).  A document id already in
        the buffer is skipped (returns False); one that cannot be stored (see
        ``indexes.encode_doc_name``) raises ``ValueError``.  Fingerprints at character
        offsets beyond ``MAX_POSITION`` are dropped with a warning."""
        indexes.encode_doc_name(doc_id)
        if location is not None and self.corpus_file is None:
            raise ValueError("a document location needs the buffer's corpus_file")
        if doc_id in self.doc_id_map:
            return False
        int_id = len(self.to_external)
        self.doc_id_map[doc_id] = int_id
        self.to_external.append(doc_id)
        if int_id >= len(self.locations):
            self.locations = np.concatenate([self.locations, np.empty(self._DOC_CHUNK, dtype=indexes.LOCATION_DTYPE)])
        self.locations[int_id] = indexes.NO_LOCATION if location is None else (0, *location)

        if len(positions) and positions[-1] > MAX_POSITION:
            n_kept = int(np.searchsorted(positions, MAX_POSITION, side="right"))
            print(
                f"Warning: document {doc_id!r} is longer than {MAX_POSITION + 1:,} characters; "
                f"keeping the fingerprints of its first {MAX_POSITION + 1:,} ({len(fps) - n_kept:,} dropped)", flush=True,
            )
            fps, positions = fps[:n_kept], positions[:n_kept]

        n = len(fps)
        if self.size + n > len(self.entries):
            extra = max(self._CHUNK, n)
            new_buf = np.empty(self.size + extra, dtype=self._DTYPE)
            new_buf[: self.size] = self.entries[: self.size]
            self.entries = new_buf  # old buffer freed when refcount drops to 0

        end = self.size + n
        chunk = self.entries[self.size : end]
        chunk["fp"] = fps
        chunk["doc"] = int_id
        chunk["pos"] = positions
        self.size = end
        return True

    @property
    def doc_count(self) -> int:
        return len(self.to_external)

    def save(self, index_dir: str) -> None:
        """Write the buffered entries as a shard directory."""
        print(f"Exporting shard to {index_dir}...", end="", flush=True)
        n_docs = len(self.to_external)

        # Doc ids are the names' ranks in hash order: document i of insertion order
        # becomes doc perm[i]; the entries are regrouped by doc id (stably, keeping
        # position order).
        names = indexes.encode_doc_names(self.to_external)
        order = indexes.doc_name_order(names)
        perm = np.empty(n_docs, dtype=np.uint32)
        perm[order] = np.arange(n_docs, dtype=np.uint32)
        doc_names = names[order]
        doc_locations = self.locations[:n_docs][order]
        corpus_files = [self.corpus_file] if self.corpus_file is not None else []
        docs = perm[self.entries["doc"][: self.size]]
        view = self.entries[: self.size][np.argsort(docs, kind="stable")]
        view["doc"] = np.sort(docs)
        del docs
        forward_bounds = np.zeros(n_docs + 1, dtype=np.uint64)
        np.cumsum(np.bincount(view["doc"], minlength=n_docs), out=forward_bounds[1:])

        # A stable sort by fingerprint gives the vocabulary and every entry's
        # fingerprint id; within a fingerprint the doc ids stay increasing, so the
        # distinct (fingerprint, doc) pairs give df and the heads.
        order = np.argsort(view["fp"], kind="stable")
        sorted_fp = view["fp"][order]
        is_new_fp = np.ones(len(sorted_fp), dtype=bool)
        is_new_fp[1:] = sorted_fp[1:] != sorted_fp[:-1]
        fingerprints = sorted_fp[is_new_fp]
        sorted_fp_ids = (np.cumsum(is_new_fp) - 1).astype(np.uint64)
        del sorted_fp

        forward_entries = np.empty(len(view), dtype=indexes.FORWARD_DTYPE)
        forward_entries["fp"][order] = sorted_fp_ids  # scatter back to doc id order
        forward_entries["position"] = view["pos"]

        sorted_docs = view["doc"][order]
        distinct = is_new_fp.copy()
        distinct[1:] |= sorted_docs[1:] != sorted_docs[:-1]
        pair_fps, pair_docs = sorted_fp_ids[distinct], sorted_docs[distinct]
        del order, sorted_docs, sorted_fp_ids
        df = np.bincount(pair_fps.astype(np.int64), minlength=len(fingerprints))
        heads = pair_docs[_rank_in_group(pair_fps) < self.k].astype(indexes.DOC_ID_DTYPE)

        ForwardIndex.save(
            index_dir, self.meta, doc_names, fingerprints, forward_bounds, forward_entries, df, heads, self.k,
            doc_locations=doc_locations, corpus_files=corpus_files,
        )
        print("Done.")


def _rank_in_group(keys: np.ndarray) -> np.ndarray:
    """Rank of each element within its run of equal ``keys`` (0 for the first of a run)."""
    n = len(keys)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    first = np.ones(n, dtype=bool)
    first[1:] = keys[1:] != keys[:-1]
    starts = np.flatnonzero(first)
    return np.arange(n) - np.repeat(starts, np.diff(np.append(starts, n)))


def _concat_ranges(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Concatenation of ``arange(s, s + l)`` for each ``(s, l)``."""
    lengths = np.asarray(lengths, dtype=np.int64)
    total = int(lengths.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    out_starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    return np.repeat(np.asarray(starts, dtype=np.int64) - out_starts, lengths) + np.arange(total)


#####################################################
# STEP 2: MERGE
#####################################################

# Peak heap bytes per gathered fingerprint of a range inside a merging worker: the
# hashes and df, the unique copy, the inverse index, the translation ids, the head
# entries (fingerprint and doc per entry) and the sorts' temporaries.
_BYTES_PER_FINGERPRINT = 128

# Peak heap bytes per forward entry held by a worker handling a doc range: the
# packed entries, their fingerprint ids, the translated copy, the reordering index.
_BYTES_PER_ENTRY = 48


class Merger:
    """Merges partial index directories into one partial index.

    Args:
        n_workers: Number of worker processes (default: the CPUs available to this
            process).
        max_memory_gb: Memory budget shared by the workers; it only sets how many
            fingerprint and doc ranges the work is cut into (default: 80% of the
            memory currently available).
    """

    def __init__(self, n_workers: Optional[int] = None, max_memory_gb: Optional[float] = None):
        self.n_workers, self.max_memory_gb = _resolve_resources(n_workers, max_memory_gb)

    def merge_dir(self, shards_dir: str, output_dir: str) -> None:
        """Merge every index found in ``shards_dir`` (subdirectories holding a
        meta.json, in sorted order)."""
        self.merge(_find_indexes(shards_dir), output_dir)

    def merge(self, index_dirs: List[str], output_dir: str) -> None:
        """Merge partial indexes with equal fingerprint parameters and head lengths
        (document ids are assumed unique across them)."""
        if not index_dirs:
            raise ValueError("At least one index directory must be provided")
        print(f"Merging {len(index_dirs)} indexes into {output_dir}")

        meta, k = _common_meta(index_dirs)
        os.makedirs(output_dir, exist_ok=True)
        parts_dir = os.path.join(output_dir, "_parts")
        os.makedirs(parts_dir, exist_ok=True)

        # Doc ids and names.  The per-input tables local doc id -> merged doc id are
        # the doc counterpart of the fingerprint translation tables of pass 2.
        doc_maps, corpus_files = _merge_doc_infos(index_dirs, output_dir)
        n_docs = sum(len(m) for m in doc_maps)
        doc_map_paths = [os.path.join(parts_dir, f"docs-{s:05d}.npy") for s in range(len(index_dirs))]
        for path, doc_map in zip(doc_map_paths, doc_maps):
            assert np.all(np.diff(doc_map.astype(np.int64)) > 0)  # what makes heads mergeable
            np.save(path, doc_map)
        del doc_maps

        n_forward = [_npy_length(os.path.join(d, indexes.FORWARD_ENTRIES_FILE)) for d in index_dirs]
        n_input_fps = [_npy_length(os.path.join(d, indexes.FINGERPRINTS_FILE)) for d in index_dirs]
        total_forward, total_input_fps = sum(n_forward), sum(n_input_fps)

        # Pass 1: distinct fingerprints and head entries per range, hence where each
        # range starts in the output.
        bounds = self._partition_bounds(index_dirs, total_input_fps)
        ranges = list(zip(bounds[:-1], bounds[1:]))
        print(f"Counting fingerprints of {len(ranges)} ranges with {self.n_workers} workers...", flush=True)
        counts = self._run(_count_range, [(index_dirs, lo, hi, k) for lo, hi in ranges], "ranges")
        fp_bases = np.concatenate(([0], np.cumsum([n for n, _ in counts]))).tolist()
        head_bases = np.concatenate(([0], np.cumsum([n for _, n in counts]))).tolist()
        n_fps, n_head_entries = fp_bases[-1], head_bases[-1]
        if n_fps > indexes.MAX_FP_ID:
            raise ValueError(f"Merged index would exceed the {indexes.FP_BITS}-bit fingerprint id limit")

        # Preallocate the outputs; workers fill disjoint slices in place.
        out = {
            indexes.FINGERPRINTS_FILE: (np.uint64, n_fps),
            indexes.FINGERPRINT_BLOCKS_FILE: (np.uint64, -(-n_fps // indexes.FINGERPRINT_BLOCK)),
            indexes.DF_FILE: (indexes.DF_DTYPE, n_fps),
            indexes.HEADS_FILE: (indexes.DOC_ID_DTYPE, n_head_entries),
            indexes.FORWARD_BOUNDS_FILE: (np.uint64, n_docs + 1),
            indexes.FORWARD_ENTRIES_FILE: (indexes.ENTRY_DTYPE, total_forward),
        }
        for name, (dtype, n) in out.items():
            np.lib.format.open_memmap(os.path.join(output_dir, name), mode="w+", dtype=dtype, shape=(n,))
        remap_dtype = np.uint32 if n_fps < 2**32 else np.uint64
        remap_paths = [os.path.join(parts_dir, f"remap-{s:05d}.npy") for s in range(len(index_dirs))]
        for path, n in zip(remap_paths, n_input_fps):
            np.lib.format.open_memmap(path, mode="w+", dtype=remap_dtype, shape=(n,))

        # Pass 2: fingerprints, df, heads and translation tables, per range.
        print(f"Merging {len(ranges)} fingerprint ranges with {self.n_workers} workers...", flush=True)
        tasks = [
            (index_dirs, doc_map_paths, remap_paths, output_dir, lo, hi, k, fp_base, head_base)
            for (lo, hi), fp_base, head_base in zip(ranges, fp_bases, head_bases)
        ]
        merged = self._run(_merge_range, tasks, "ranges")
        if sum(n for n, _ in merged) != n_fps or sum(n for _, n in merged) != n_head_entries:
            raise RuntimeError("Merged fingerprint counts do not match the inputs")

        # Pass 3: forward index, by merged doc id range (doc ids follow the name
        # hashes, so equal-width ranges hold about equal numbers of entries).
        doc_ranges = _doc_ranges(n_docs, total_forward, self.n_workers, self.max_memory_gb)
        print(f"Merging the forward index in {len(doc_ranges)} doc ranges with {self.n_workers} workers...", flush=True)
        tasks = [(index_dirs, doc_map_paths, remap_paths, output_dir, lo, hi) for lo, hi in doc_ranges]
        merged = self._run(_merge_doc_range, tasks, "ranges")
        if sum(n for n, _ in merged) != n_docs or sum(n for _, n in merged) != total_forward:
            raise RuntimeError("Merged document or forward entry counts do not match the inputs")
        _write_at(os.path.join(output_dir, indexes.FORWARD_BOUNDS_FILE), n_docs, np.array([total_forward], dtype=np.uint64))

        _write_head_blocks(output_dir, k)
        shutil.rmtree(parts_dir)
        indexes.write_meta(output_dir, meta, k, min_df=1, corpus_files=corpus_files)
        print(f"Merged index: {n_docs:,} documents, {n_fps:,} fingerprints, {total_forward:,} forward entries. Done.")

    def _run(self, fn, tasks: list, unit: str) -> list:
        return _run_pool(self.n_workers, fn, tasks, unit)

    def _partition_bounds(self, index_dirs: List[str], total_fps: int) -> List[int]:
        """Cut the 64-bit hash space into ranges gathering about equal numbers of
        input fingerprints: at least ``n_workers`` ranges, and enough for one range to
        fit a worker's share of the memory budget.

        Hashes are far from uniform, so the cuts are quantiles estimated from the
        hashes at evenly spaced ranks of every input's sorted vocabulary.  Returns
        strictly increasing boundaries from 0 to 2**64.
        """
        per_part = max(1, int(self.max_memory_gb * 2**30 / self.n_workers / _BYTES_PER_FINGERPRINT))
        n_parts = max(self.n_workers, -(-total_fps // per_part))
        samples, weights = [], []
        for index_dir in index_dirs:
            fingerprints = np.load(os.path.join(index_dir, indexes.FINGERPRINTS_FILE), mmap_mode="r")
            n = len(fingerprints)
            if n:
                ranks = np.linspace(0, n, 100 * n_parts, endpoint=False).astype(np.int64)
                samples.append(fingerprints[ranks])
                weights.append(np.full(len(ranks), n / len(ranks)))
        if not samples:
            return [0, 2**64]
        samples, weights = np.concatenate(samples), np.concatenate(weights)
        order = np.argsort(samples)
        cumulative = np.cumsum(weights[order])
        targets = np.arange(1, n_parts) * (total_fps / n_parts)
        cuts = samples[order][np.minimum(np.searchsorted(cumulative, targets), len(order) - 1)]
        bounds = [0, *sorted(set(cuts.tolist()) - {0}), 2**64]
        print(
            f"Splitting {total_fps:,} input fingerprints into {len(bounds) - 1} ranges "
            f"(~{total_fps // n_parts:,} fingerprints, ~{total_fps / n_parts * _BYTES_PER_FINGERPRINT / 2**30:.1f} GB per worker)"
        )
        return bounds


def _doc_ranges(n_docs: int, n_entries: int, n_workers: int, max_memory_gb: float) -> List[Tuple[int, int]]:
    """Equal-width doc id ranges: at least ``n_workers``, and enough for one range's
    entries to fit a worker's share of the memory budget."""
    per_part = max(1, int(max_memory_gb * 2**30 / n_workers / _BYTES_PER_ENTRY))
    n_parts = min(max(n_workers, -(-n_entries // per_part)), max(n_docs, 1))
    doc_bounds = np.linspace(0, n_docs, n_parts + 1).astype(np.int64).tolist()
    return list(zip(doc_bounds[:-1], doc_bounds[1:]))


def _common_meta(index_dirs: List[str]) -> Tuple[Dict[str, Any], int]:
    """The fingerprint parameters and head length shared by all inputs, raising if
    they differ or if an input has already dropped its singletons (``min_df > 1``)."""
    meta, k = None, None
    for index_dir in index_dirs:
        source_meta, source_k, min_df = indexes.read_meta(index_dir)
        if min_df > 1:
            raise ValueError(f"{index_dir} has dropped its singletons (min_df = {min_df}) and cannot be merged")
        if meta is not None and source_meta != meta:
            raise ValueError(f"Incompatible fingerprint metadata in {index_dir}")
        if k is not None and source_k != k:
            raise ValueError(f"Head length {source_k} of {index_dir} differs from the other inputs' ({k})")
        meta, k = source_meta, source_k
    return meta, k


def _merge_doc_infos(index_dirs: List[str], output_dir: str) -> Tuple[List[np.ndarray], List[str]]:
    """Write the document names and locations of the merged index, in merged doc id
    order (the rank of every name among all inputs' names in hash order), and
    return, per input, the increasing array ``local doc id -> merged doc id``, and
    the merged list of corpus files (the inputs' lists, deduplicated), which the
    locations' ``file`` fields are renumbered to."""
    for index_dir in index_dirs:
        if not os.path.isfile(os.path.join(index_dir, indexes.DOC_INFOS_FILE)):
            raise ValueError(f"{index_dir} has no {indexes.DOC_INFOS_FILE}: an index of an older format; rebuild it")
    inputs = [np.load(os.path.join(d, indexes.DOC_INFOS_FILE), mmap_mode="r") for d in index_dirs]
    file_codes: Dict[str, int] = {}  # merged corpus file list, in order of first appearance
    locations = []
    for index_dir, infos in zip(index_dirs, inputs):
        local_files = indexes.read_corpus_files(index_dir)
        files = np.asarray(infos["file"])
        if np.any((files != indexes.NO_FILE) & (files >= len(local_files))):
            raise ValueError(f"{index_dir}: document locations refer to a corpus file beyond the {len(local_files)} listed")
        # Local file codes to merged ones; NO_FILE (clipped to the extra last slot) stays NO_FILE.
        renumber = np.array([file_codes.setdefault(f, len(file_codes)) for f in local_files] + [indexes.NO_FILE], dtype=np.uint32)
        loc = np.empty(len(infos), dtype=indexes.LOCATION_DTYPE)
        loc["file"] = renumber[np.minimum(files, len(local_files))]
        loc["offset"] = infos["offset"]
        loc["length"] = infos["length"]
        locations.append(loc)
    corpus_files = list(file_codes)
    counts = [len(a) for a in inputs]
    width = max(a.dtype["name"].itemsize for a in inputs)
    names = np.concatenate([np.asarray(a["name"]).astype(f"S{width}") for a in inputs])
    locations = np.concatenate(locations)
    del inputs
    order = indexes.doc_name_order(names)
    merged = np.empty(len(names), dtype=indexes.DOC_ID_DTYPE)
    merged[order] = np.arange(len(names), dtype=indexes.DOC_ID_DTYPE)
    names = names[order]
    repeated = int(np.count_nonzero(names[1:] == names[:-1]))
    if repeated:
        print(f"Warning: {repeated:,} document names occur in several inputs", flush=True)
    indexes.write_doc_infos(output_dir, names, locations[order], len(corpus_files))
    print(f"Merged document table: {len(names):,} documents.")
    starts = np.concatenate(([0], np.cumsum(counts))).tolist()
    return [merged[a:b] for a, b in zip(starts, starts[1:])], corpus_files


_INDEXES: Dict[str, ForwardIndex] = {}  # indexes opened by this worker process


def _open_index(index_dir: str) -> ForwardIndex:
    if index_dir not in _INDEXES:
        _INDEXES[index_dir] = ForwardIndex(index_dir)
    return _INDEXES[index_dir]


def _locate_range(index_dir: str, lo: int, hi: int) -> Tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """The fingerprints of one partial input lying in the hash range [lo, hi): their
    hashes, the id of the first one, their df and their concatenated heads (views on
    the memory-mapped files)."""
    index = _open_index(index_dir)
    fingerprints = index.fingerprints
    i = int(np.searchsorted(fingerprints, np.uint64(lo)))
    j = len(fingerprints) if hi >= 2**64 else int(np.searchsorted(fingerprints, np.uint64(hi)))
    return fingerprints[i:j], i, index.df[i:j], index.head_range(i, j)


def _gather_range(index_dirs: List[str], lo: int, hi: int):
    """The inputs' slices of [lo, hi) (see ``_locate_range``), the unique hashes, the
    index of each gathered hash in them, and the merged df (int64)."""
    located = [_locate_range(d, lo, hi) for d in index_dirs]
    hashes = np.concatenate([np.asarray(h) for h, _, _, _ in located])
    dfs = np.concatenate([np.asarray(d, dtype=np.int64) for _, _, d, _ in located])
    unique_fps, inverse = np.unique(hashes, return_inverse=True)
    merged_df = np.bincount(inverse, weights=dfs, minlength=len(unique_fps)).astype(np.int64)
    return located, unique_fps, inverse, merged_df


def _count_range(task) -> Tuple[int, int]:
    """Pool job: number of distinct fingerprints and of head entries of the hash
    range [lo, hi) across the inputs."""
    index_dirs, lo, hi, k = task
    _, _, _, merged_df = _gather_range(index_dirs, lo, hi)
    return len(merged_df), int(indexes.head_lengths(merged_df, k).sum())


def _merge_range(task) -> Tuple[int, int]:
    """Pool job: write the merged fingerprints, df, heads and lookup blocks of the
    hash range [lo, hi), from id ``fp_base`` and head offset ``head_base`` on, and
    each input's translation table for the range.  Returns the numbers written."""
    index_dirs, doc_map_paths, remap_paths, output_dir, lo, hi, k, fp_base, head_base = task
    located, unique_fps, inverse, merged_df = _gather_range(index_dirs, lo, hi)
    heads = _merged_heads(located, doc_map_paths, inverse, merged_df, k)

    _write_at(os.path.join(output_dir, indexes.FINGERPRINTS_FILE), fp_base, unique_fps)
    _write_at(os.path.join(output_dir, indexes.DF_FILE), fp_base, merged_df.astype(indexes.DF_DTYPE))
    _write_at(os.path.join(output_dir, indexes.HEADS_FILE), head_base, heads)
    first_block, blocks = _block_entries(unique_fps, fp_base)
    _write_at(os.path.join(output_dir, indexes.FINGERPRINT_BLOCKS_FILE), first_block, blocks, sync=False)
    offset = 0
    for remap_path, (input_fps, first_id, _, _) in zip(remap_paths, located):
        n = len(input_fps)
        if n:
            remap = np.load(remap_path, mmap_mode="r")
            _write_at(remap_path, first_id, (fp_base + inverse[offset : offset + n]).astype(remap.dtype), sync=False)
        offset += n
    return len(unique_fps), len(heads)


def _merged_heads(located, doc_map_paths, inverse: np.ndarray, merged_df: np.ndarray, k: int) -> np.ndarray:
    """The merged heads of a gathered range, concatenated in the order of the unique
    hashes: the mapped head entries of every input, sorted by merged fingerprint then
    doc id, cut to the first ``min(df, k)`` of each fingerprint."""
    head_fps, head_docs, offset = [], [], 0
    for (input_fps, _, input_df, input_heads), doc_map_path in zip(located, doc_map_paths):
        n = len(input_fps)
        if n:
            head_fps.append(np.repeat(inverse[offset : offset + n], indexes.head_lengths(input_df, k)))
            head_docs.append(np.load(doc_map_path, mmap_mode="r")[np.asarray(input_heads)])
        offset += n
    if not head_fps:
        return np.empty(0, dtype=indexes.DOC_ID_DTYPE)
    head_fps, head_docs = np.concatenate(head_fps), np.concatenate(head_docs)
    order = np.lexsort((head_docs, head_fps))
    head_fps, head_docs = head_fps[order], head_docs[order]
    heads = head_docs[_rank_in_group(head_fps) < k]
    assert len(heads) == indexes.head_lengths(merged_df, k).sum(), "the inputs' heads do not add up"
    return np.ascontiguousarray(heads, dtype=indexes.DOC_ID_DTYPE)


def _block_entries(sorted_hashes: np.ndarray, rank_base: int) -> Tuple[int, np.ndarray]:
    """The entries of ``fingerprint_blocks`` falling in a slice of the hash order that
    starts at rank ``rank_base``: ``(index of the first one, values)``."""
    block = indexes.FINGERPRINT_BLOCK
    first_rank = -(-rank_base // block) * block
    return first_rank // block, sorted_hashes[first_rank - rank_base :: block]


def _merge_doc_range(task) -> Tuple[int, int]:
    """Pool job: write in place the forward entries and bounds of the merged doc id
    range [lo, hi), fingerprint ids translated.  Returns the range's numbers of
    documents and of entries."""
    index_dirs, doc_map_paths, remap_paths, output_dir, lo, hi = task
    # In every input, the documents of the range are the contiguous local range
    # [a, b); merged entries being in doc id order, the range's entries start after
    # every input's entries of smaller merged ids.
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
            remap = np.load(remap_path, mmap_mode="r")
            chunk = indexes.replace_fp_ids(chunk, remap[indexes.entry_fp_ids(chunk)])
            merged_ids.append(np.asarray(doc_map[a:b]))
            lengths.append(np.diff(local_bounds))
            entries.append(chunk)
    if not merged_ids:
        return 0, 0
    merged_ids, lengths, entries = map(np.concatenate, (merged_ids, lengths, entries))
    entries, out_starts = _by_doc_id(merged_ids, lengths, entries)
    _write_at(os.path.join(output_dir, indexes.FORWARD_ENTRIES_FILE), entry_start, entries)
    _write_at(os.path.join(output_dir, indexes.FORWARD_BOUNDS_FILE), lo, (entry_start + out_starts).astype(np.uint64))
    return len(lengths), len(entries)


def _by_doc_id(doc_ids: np.ndarray, lengths: np.ndarray, entries: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Reorder the documents' entries (``lengths[d]`` consecutive entries per document,
    in the order given) by increasing doc id; returns the entries and the start of
    each document."""
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    order = np.argsort(doc_ids)
    lengths, starts = lengths[order], starts[order]
    out_starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    return entries[_concat_ranges(starts, lengths)], out_starts


#####################################################
# STEP 3: FINALISATION
#####################################################

# Peak heap bytes per fingerprint of an id chunk inside a finalising worker: hash,
# df, new id, the kept subset and its head entries (a few per shared fingerprint).
_BYTES_PER_FINALISED_FINGERPRINT = 96


class Finaliser:
    """Turns a partial index into a final one (see the module docstring, step 3).
    Arguments as for ``Merger``."""

    def __init__(self, n_workers: Optional[int] = None, max_memory_gb: Optional[float] = None):
        self.n_workers, self.max_memory_gb = _resolve_resources(n_workers, max_memory_gb)

    def finalise(self, partial_dir: str, output_dir: str, fingerprint_hashes: bool = True) -> None:
        """Write the final index of ``partial_dir`` to ``output_dir``; without the
        fingerprint hash table if ``fingerprint_hashes`` is False (see ``build_index``)."""
        meta, k, min_df = indexes.read_meta(partial_dir)
        if min_df > 1:
            raise ValueError(f"{partial_dir} already is a final index (min_df = {min_df})")
        print(f"Finalising {partial_dir} into {output_dir}")
        os.makedirs(output_dir, exist_ok=True)
        parts_dir = os.path.join(output_dir, "_parts")
        os.makedirs(parts_dir, exist_ok=True)
        shutil.copyfile(os.path.join(partial_dir, indexes.DOC_INFOS_FILE), os.path.join(output_dir, indexes.DOC_INFOS_FILE))
        corpus_files = indexes.read_corpus_files(partial_dir)
        n_fps = _npy_length(os.path.join(partial_dir, indexes.FINGERPRINTS_FILE))
        n_docs = _npy_length(os.path.join(partial_dir, indexes.FORWARD_BOUNDS_FILE)) - 1
        n_entries = _npy_length(os.path.join(partial_dir, indexes.FORWARD_ENTRIES_FILE))

        # Pass 1: kept fingerprints and head entries per id chunk, hence where each
        # chunk's kept fingerprints start in the output.
        per_chunk = max(1, int(self.max_memory_gb * 2**30 / self.n_workers / _BYTES_PER_FINALISED_FINGERPRINT))
        n_chunks = min(max(self.n_workers, -(-n_fps // per_chunk)), max(n_fps, 1))
        chunk_bounds = np.linspace(0, n_fps, n_chunks + 1).astype(np.int64).tolist()
        chunks = list(zip(chunk_bounds[:-1], chunk_bounds[1:]))
        print(f"Counting the shared fingerprints of {len(chunks)} id chunks with {self.n_workers} workers...", flush=True)
        counts = _run_pool(self.n_workers, _count_chunk, [(partial_dir, lo, hi, k) for lo, hi in chunks], "chunks")
        id_bases = np.concatenate(([0], np.cumsum([n for n, _ in counts]))).tolist()
        head_bases = np.concatenate(([0], np.cumsum([n for _, n in counts]))).tolist()
        n_kept, n_head_entries = id_bases[-1], head_bases[-1]

        out = {
            indexes.DF_FILE: (indexes.DF_DTYPE, n_kept),
            indexes.HEADS_FILE: (indexes.DOC_ID_DTYPE, n_head_entries),
            indexes.FORWARD_BOUNDS_FILE: (np.uint64, n_docs + 1),
        }
        if fingerprint_hashes:
            out[indexes.FINGERPRINTS_FILE] = (np.uint64, n_kept)
            out[indexes.FINGERPRINT_BLOCKS_FILE] = (np.uint64, -(-n_kept // indexes.FINGERPRINT_BLOCK))
        for name, (dtype, n) in out.items():
            np.lib.format.open_memmap(os.path.join(output_dir, name), mode="w+", dtype=dtype, shape=(n,))
        remap_path = os.path.join(parts_dir, "remap.npy")
        np.lib.format.open_memmap(remap_path, mode="w+", dtype=np.uint64, shape=(n_fps,))

        # Pass 2: the kept fingerprints, df, heads and lookup blocks, and the
        # translation table, per chunk.
        print(f"Compacting {n_kept:,} shared fingerprints in {len(chunks)} chunks with {self.n_workers} workers...", flush=True)
        tasks = [
            (partial_dir, output_dir, remap_path, lo, hi, k, id_base, head_base, fingerprint_hashes)
            for (lo, hi), id_base, head_base in zip(chunks, id_bases, head_bases)
        ]
        _run_pool(self.n_workers, _finalise_chunk, tasks, "chunks")

        # Pass 3: forward entries translated and filtered, by doc range, into parts.
        doc_ranges = _doc_ranges(n_docs, n_entries, self.n_workers, self.max_memory_gb)
        print(f"Filtering the forward index in {len(doc_ranges)} doc ranges with {self.n_workers} workers...", flush=True)
        tasks = [(partial_dir, remap_path, parts_dir, r, lo, hi) for r, (lo, hi) in enumerate(doc_ranges)]
        counts = _run_pool(self.n_workers, _filter_doc_range, tasks, "ranges")
        entry_starts = np.concatenate(([0], np.cumsum(counts)[:-1])).tolist()
        total_entries = int(sum(counts))

        # Pass 4: the parts into place.
        np.lib.format.open_memmap(os.path.join(output_dir, indexes.FORWARD_ENTRIES_FILE), mode="w+", dtype=indexes.ENTRY_DTYPE, shape=(total_entries,))
        tasks = [(parts_dir, r, output_dir, lo, start) for r, ((lo, _), start) in enumerate(zip(doc_ranges, entry_starts))]
        _run_pool(self.n_workers, _place_doc_range, tasks, "ranges")
        _write_at(os.path.join(output_dir, indexes.FORWARD_BOUNDS_FILE), n_docs, np.array([total_entries], dtype=np.uint64))

        _write_head_blocks(output_dir, k)
        shutil.rmtree(parts_dir)
        indexes.write_meta(output_dir, meta, k, min_df=2, corpus_files=corpus_files)
        print(
            f"Final index: {n_docs:,} documents, {n_kept:,} of {n_fps:,} fingerprints kept "
            f"(the rest are singletons), {total_entries:,} of {n_entries:,} forward entries. Done."
        )


def _count_chunk(task) -> Tuple[int, int]:
    """Pool job: number of shared fingerprints and of their head entries among the
    fingerprint ids [lo, hi)."""
    partial_dir, lo, hi, k = task
    df = np.asarray(_open_index(partial_dir).df[lo:hi], dtype=np.int64)
    shared = df[df >= 2]
    return len(shared), int(indexes.head_lengths(shared, k).sum())


def _finalise_chunk(task) -> None:
    """Pool job: write the shared fingerprints of the id chunk [lo, hi), with their df,
    heads and (if ``fingerprint_hashes``) hashes and lookup blocks, from id ``id_base``
    and head offset ``head_base`` on, and the chunk's translation table (``NO_FP``
    for singletons)."""
    partial_dir, output_dir, remap_path, lo, hi, k, id_base, head_base, fingerprint_hashes = task
    index = _open_index(partial_dir)
    df = np.asarray(index.df[lo:hi], dtype=np.int64)
    shared = np.flatnonzero(df >= 2)
    new_id = np.full(hi - lo, NO_FP, dtype=np.uint64)
    new_id[shared] = np.uint64(id_base) + np.arange(len(shared), dtype=np.uint64)
    _write_at(remap_path, lo, new_id, sync=False)
    if not len(shared):
        return
    lengths = indexes.head_lengths(df, k)
    head_starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    heads = np.asarray(index.head_range(lo, hi))[_concat_ranges(head_starts[shared], lengths[shared])]
    _write_at(os.path.join(output_dir, indexes.DF_FILE), id_base, df[shared].astype(indexes.DF_DTYPE))
    _write_at(os.path.join(output_dir, indexes.HEADS_FILE), head_base, heads)
    if fingerprint_hashes:
        hashes = np.asarray(index.fingerprints[lo:hi])[shared]
        _write_at(os.path.join(output_dir, indexes.FINGERPRINTS_FILE), id_base, hashes)
        first_block, blocks = _block_entries(hashes, id_base)
        _write_at(os.path.join(output_dir, indexes.FINGERPRINT_BLOCKS_FILE), first_block, blocks, sync=False)


def _filter_doc_range(task) -> int:
    """Pool job: the forward entries of the doc range [lo, hi), ids translated and
    singletons dropped, into part files (entries, and bounds relative to the range).
    Returns the number of entries kept."""
    partial_dir, remap_path, parts_dir, r, lo, hi = task
    all_bounds = np.load(os.path.join(partial_dir, indexes.FORWARD_BOUNDS_FILE), mmap_mode="r")
    bounds = np.asarray(all_bounds[lo : hi + 1]).astype(np.int64)
    forward = np.load(os.path.join(partial_dir, indexes.FORWARD_ENTRIES_FILE), mmap_mode="r")
    entries = np.array(forward[bounds[0] : bounds[-1]])
    lengths = np.diff(bounds)
    new_ids = np.load(remap_path, mmap_mode="r")[indexes.entry_fp_ids(entries)]
    keep = new_ids != NO_FP
    entries = indexes.replace_fp_ids(entries[keep], new_ids[keep])
    lengths = np.bincount(np.repeat(np.arange(hi - lo), lengths)[keep], minlength=hi - lo)
    _save_part(_part_path(parts_dir, "entries", r), entries)
    _save_part(_part_path(parts_dir, "bounds", r), np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.uint64))
    return len(entries)


def _place_doc_range(task) -> None:
    """Pool job: copy the part files of doc range ``r`` (first doc ``lo``, first entry
    ``entry_start``) into the forward index and delete them."""
    parts_dir, r, output_dir, lo, entry_start = task
    entries = np.load(_part_path(parts_dir, "entries", r), mmap_mode="r")
    _write_at(os.path.join(output_dir, indexes.FORWARD_ENTRIES_FILE), entry_start, entries)
    bounds = np.load(_part_path(parts_dir, "bounds", r)) + np.uint64(entry_start)
    _write_at(os.path.join(output_dir, indexes.FORWARD_BOUNDS_FILE), lo, bounds)
    del entries
    for kind in ("entries", "bounds"):
        os.remove(_part_path(parts_dir, kind, r))


def _part_path(parts_dir: str, kind: str, r: int) -> str:
    return os.path.join(parts_dir, f"{kind}-{r:05d}.npy")


def _save_part(path: str, array: np.ndarray) -> None:
    """``np.save``, then drop the data from the page cache (see ``_drop_cache``)."""
    with open(path, "wb") as f:
        np.save(f, array)
        _drop_cache(f)


#####################################################
# Shared machinery
#####################################################


def _run_pool(n_workers: int, fn, tasks: list, unit: str, on_result=None) -> list:
    """Run fn over the tasks in a process pool; results in task order.
    ``on_result(task_index, result)``, if given, is called in the parent as each
    task completes (in completion order); the result is then not kept."""
    results = [None] * len(tasks)
    progress = _Progress(len(tasks), unit)
    # A ProcessPoolExecutor (unlike multiprocessing.Pool) fails every pending task
    # when a worker is killed, e.g. by the OOM killer of a SLURM job, instead of
    # silently replacing the worker and waiting forever for the lost task.
    pool = ProcessPoolExecutor(n_workers, mp_context=mp.get_context("spawn"))
    try:
        pending = {pool.submit(fn, task): k for k, task in enumerate(tasks)}
        while pending:
            done, _ = wait(pending, timeout=progress.seconds_to_next_report(), return_when=FIRST_COMPLETED)
            for future in done:
                k = pending.pop(future)
                result = future.result()  # re-raises a worker's exception
                if on_result is None:
                    results[k] = result
                else:
                    on_result(k, result)
            progress.update(len(done))
    except BrokenProcessPool as e:
        raise RuntimeError(
            "A worker died unexpectedly (most likely killed by the kernel for "
            "running out of memory): lower n_workers or raise the job's memory limit."
        ) from e
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return results


class _Progress:
    """Timestamped progress lines for a pool of parallel tasks, at most one a minute."""

    def __init__(self, total: int, unit: str, every: float = 60.0):
        self.total, self.unit, self.every = total, unit, every
        self.done = 0
        self.start = self.last_print = time.monotonic()

    def seconds_to_next_report(self) -> float:
        return max(0.0, self.every - (time.monotonic() - self.last_print))

    def update(self, n_done: int) -> None:
        self.done += n_done
        if self.seconds_to_next_report() == 0 or self.done == self.total:
            self.last_print = time.monotonic()
            elapsed = int(self.last_print - self.start)
            print(
                f"[{time.strftime('%H:%M:%S')}] {self.done}/{self.total} {self.unit} done, "
                f"elapsed {elapsed // 3600}:{elapsed // 60 % 60:02d}:{elapsed % 60:02d}",
                flush=True,
            )


def _npy_length(path: str) -> int:
    """Number of entries of a 1-d .npy file (only the header is read)."""
    return np.load(path, mmap_mode="r").shape[0]


def _write_head_blocks(index_dir: str, k: int) -> None:
    df = np.load(os.path.join(index_dir, indexes.DF_FILE), mmap_mode="r")
    np.save(os.path.join(index_dir, indexes.HEAD_BLOCKS_FILE), indexes.head_blocks(df, k))


def _drop_cache(f) -> None:
    """Write a file back and drop it from the page cache: the cache counts against
    the memory limit of a SLURM job (cgroup), so the gigabytes streamed through a
    build must not compete with the workers."""
    f.flush()
    os.fsync(f.fileno())
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def _write_at(path: str, start: int, array: np.ndarray, sync: bool = True) -> None:
    """Write ``array`` over rows [start, start + len(array)) of a preallocated 1-d
    .npy file; with ``sync`` (the large writes) the data is then dropped from the
    page cache."""
    if not len(array):
        return
    target = np.load(path, mmap_mode="r")  # for the header size and sanity checks
    if array.dtype != target.dtype or array.ndim != 1 or start + len(array) > len(target):
        raise ValueError(f"Cannot write {len(array)} {array.dtype} rows at {start} of {path}")
    data_offset, itemsize = target.offset, target.dtype.itemsize
    del target
    with open(path, "r+b") as f:
        f.seek(data_offset + start * itemsize)
        np.ascontiguousarray(array).tofile(f)
        if sync:
            _drop_cache(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build, merge and finalise forward fingerprint indexes.")
    subparsers = parser.add_subparsers(dest="task", required=True)

    index_parser = subparsers.add_parser("index", help="Build an index from a corpus file")
    index_parser.add_argument("corpus_file", help="Corpus file (.jsonl, .jsonl.gz or .jsonl.zst)")
    index_parser.add_argument("index_dir", help="Directory of the resulting index")
    index_parser.add_argument("--length", type=int, default=4, help="k-gram length (default: 4)")
    index_parser.add_argument("--window_size", type=int, default=8, help="Winnowing window size (default: 8)")
    index_parser.add_argument("--stop_after", type=int, default=None, help="Index only this many documents")
    index_parser.add_argument("--nb_heads", type=int, default=16, metavar="K", help="Head length (default: 16)")

    merge_parser = subparsers.add_parser("merge", help="Merge the partial indexes found in a directory into one")
    merge_parser.add_argument("indexes_dir", help="Directory whose subdirectories are the indexes to merge")
    merge_parser.add_argument("output_dir", help="Directory of the merged index")

    finalise_parser = subparsers.add_parser("finalise", help="Turn a partial index into a final one")
    finalise_parser.add_argument("partial_dir", help="Directory of the partial index")
    finalise_parser.add_argument("output_dir", help="Directory of the final index")

    for p in (index_parser, merge_parser):
        p.add_argument(
            "--no_compact_index", dest="compact_index", action="store_false",
            help="Keep every fingerprint (min_df = 1) instead of finalising the index: for an index to be merged later",
        )
    for p in (index_parser, merge_parser, finalise_parser):
        p.add_argument(
            "--no_fingerprint_hashes", dest="fingerprint_hashes", action="store_false",
            help="Write the final index without its fingerprint hash table (only needed to look up hashes, "
            "e.g. to query the index with new text; the clustering does not use it)",
        )
        p.add_argument("--delete_existing", action="store_true", help="Replace an existing index")
        p.add_argument("--n_workers", type=int, default=None, help="Number of worker processes (default: the CPUs available)")
        p.add_argument("--max_memory_gb", type=float, default=None, help="Memory budget in GB (default: 80%% of the available memory; set it inside SLURM jobs)")

    args = parser.parse_args()
    if args.task == "index":
        build_index(
            args.corpus_file, args.index_dir, args.length, args.window_size, args.n_workers, args.max_memory_gb,
            args.stop_after, args.delete_existing, compact_index=args.compact_index, nb_heads=args.nb_heads,
            fingerprint_hashes=args.fingerprint_hashes,
        )
    elif args.task == "merge":
        merge_indexes(
            args.indexes_dir, args.output_dir, args.n_workers, args.max_memory_gb, args.delete_existing,
            compact_index=args.compact_index, fingerprint_hashes=args.fingerprint_hashes,
        )
    else:
        finalise_index(
            args.partial_dir, args.output_dir, args.n_workers, args.max_memory_gb, args.delete_existing,
            fingerprint_hashes=args.fingerprint_hashes,
        )
