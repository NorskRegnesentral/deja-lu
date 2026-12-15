"""On-disk index of the winnowed fingerprints of a corpus.

What an index holds
-------------------
- The **forward index**: for every document, its fingerprints and their positions,
  in position order.  The position of a fingerprint is the character offset, in
  the document string, of the first token of its k-gram (``winnower.POSITIONS``);
  the k-gram's extent is not stored.  Documents are addressed by a *doc id*: the rank
  of the document's name among all names sorted by their 64-bit hash (ties by
  name; see :func:`doc_name_order`).  Ids are thus pseudo-random with respect to
  the corpus order (so that "the smallest doc id holding a fingerprint" is not
  biased towards the first documents), depend only on the set of names, and
  need no auxiliary table to look a name up.
- For every fingerprint, its **document frequency** ``df`` (the number of documents
  containing it) and its **posting head**: the ``min(df, K)`` smallest ids of the
  documents containing it.  ``K`` is fixed when the index is built.
- Optionally, a sorted array of the **fingerprint hashes** (64 bit).  The *fingerprint id* 
  of a hash is its rank, and forward entries store that id, so any per-fingerprint array 
  is indexed directly.

``min_df`` (``meta.json``) is the smallest document frequency the index keeps: ``1``
when every fingerprint of the corpus is there, ``2`` once the singletons have been
dropped (``index_builder.Finaliser``), which is what the clustering needs.  Dropping
them is a one-way step: such an index can no longer be merged with others.

Files
-----
- ``meta.json``: winnower parameters, ``"heads"`` (``K``), ``"min_df"`` and
  ``"corpus_files"`` (the paths of the corpus files the documents come from)
- ``forward_bounds.npy`` (uint64, ``n_docs + 1``), ``forward_entries.npy`` (uint64,
  one packed ``(fingerprint id, position)`` per entry): the forward index
- ``doc_infos.npy`` (structured, ``n_docs``): per document, its ``name`` (UTF-8,
  NUL-padded to ``S<W>``) and the location of its JSONL line in the corpus: the
  ``file`` (an index into ``"corpus_files"``, or ``NO_FILE`` when unknown), and the
  byte ``offset`` and ``length`` of the line (line terminator excluded) in the
  decompressed corpus file
- ``df.npy`` (uint32, ``n_fps``): the document frequency of every fingerprint id
- ``heads.npy`` (uint64, ``sum(min(df, K))``): the posting heads, concatenated in id order
- ``head_blocks.npy`` (uint64, ``n_fps / HEAD_BLOCK + 1``): offsets into ``heads.npy``
- ``fingerprints.npy`` (uint64, ``n_fps``): the sorted hashes (optional, see below)
- ``fingerprint_blocks.npy`` (uint64, ``n_fps / FINGERPRINT_BLOCK``): every
  ``FINGERPRINT_BLOCK``-th hash, the in-RAM top level of the hash lookup

``meta.json`` is written last: its presence marks a complete index directory.  

Technical details
-----
Arrays are memory-mapped when the index is opened. The entries of document ``d`` are
``forward_entries[forward_bounds[d]:forward_bounds[d + 1]]``, each packing a
fingerprint id (``FP_BITS`` high bits) and a character offset (``POSITION_BITS`` low
bits, so documents are indexed up to their first ``2**POSITION_BITS`` characters);
:func:`unpack_entries` yields the ``FORWARD_DTYPE`` view.  

Since doc ids follow the name hashes, name -> id is a binary search over the stored names.

The document locations let :meth:`ForwardIndex.retrieve_doc` read a document back
from its corpus file: a direct seek in a plain ``.jsonl`` file, the decompression
of one block in a ``.jsonl.gz`` or ``.jsonl.zst`` file in its seekable layout
(``seekable.make_seekable``; the offsets are those of the decompressed stream, so
converting a file does not change them).  The paths are stored as given to the
indexer.

``head_blocks`` holds the offset of the head of every ``HEAD_BLOCK``-th fingerprint
id (plus the total); within a block, the offsets follow from ``df``.  

``fingerprints.npy`` and ``fingerprint_blocks.npy`` are only needed to translate
hashes into ids (:meth:`ForwardIndex.fingerprint_ids`), which merging and
finalising do but the clustering does not; an index with ``min_df >= 2`` may be
written without them (``fingerprint_hashes=False``).
"""

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import orjson
from numba import njit

from . import utils, winnower

DOC_ID_DTYPE = np.uint64
MAX_DOC_NAME_BYTES = 255  # of the UTF-8 encoding of a document name
DF_DTYPE = np.uint32
ENTRY_DTYPE = np.uint64  # a packed forward entry

# The location of a document's JSONL line in the corpus: the corpus file (an index
# into the "corpus_files" list of meta.json), and the byte offset and length of the
# line in the decompressed file.
LOCATION_DTYPE = np.dtype([("file", np.uint32), ("offset", np.uint64), ("length", np.uint32)])
NO_FILE = 2**32 - 1  # the file of a document whose location is unknown
NO_LOCATION = (NO_FILE, 0, 0)

# A packed entry: fingerprint id << POSITION_BITS | position (character offset).
FP_BITS, POSITION_BITS = 40, 24
MAX_FP_ID = 2**FP_BITS - 1
MAX_POSITION = 2**POSITION_BITS - 1
NO_FP = MAX_FP_ID  # marks a dropped fingerprint in the translation table of a finalisation
FORWARD_DTYPE = np.dtype([("fp", np.uint64), ("position", np.uint32)])  # an unpacked entry

# Fingerprints per block of the hash lookup (512 uint64 = one 4 KiB page) and per
# block of head offsets.
FINGERPRINT_BLOCK = 512
HEAD_BLOCK = 512

TEXT_CHUNK = 4096  # documents read back together by ForwardIndex.text_lengths

META_FILE = "meta.json"
FINGERPRINTS_FILE = "fingerprints.npy"
FINGERPRINT_BLOCKS_FILE = "fingerprint_blocks.npy"
FORWARD_BOUNDS_FILE = "forward_bounds.npy"
FORWARD_ENTRIES_FILE = "forward_entries.npy"
DOC_INFOS_FILE = "doc_infos.npy"
DF_FILE = "df.npy"
HEADS_FILE = "heads.npy"
HEAD_BLOCKS_FILE = "head_blocks.npy"

META_HEADS_KEY = "heads"
META_MIN_DF_KEY = "min_df"
META_CORPUS_FILES_KEY = "corpus_files"


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


class ForwardIndex:
    """Read access to an index directory (see the module docstring).

    Everything is memory-mapped, so opening an index costs no RAM beyond the two
    small block arrays.  ``df`` is exposed as an array (``index.df[entries["fp"]]``
    gathers the frequencies of a document's fingerprints); ``df_in_memory`` reads it
    into RAM instead.  ``names_in_memory`` reads the document names into RAM (one
    sequential read, the name width -- e.g. 32 bytes -- per document): looking up
    the names of scattered ids, or the id of a name, then costs no disk read.
    """

    def __init__(self, index_dir: str, df_in_memory: bool = False, names_in_memory: bool = False):
        self.index_dir = index_dir
        self._meta, self._k, self._min_df = read_meta(index_dir)
        self._corpus_files = read_corpus_files(index_dir)

        def load(name):
            return np.load(os.path.join(index_dir, name), mmap_mode="r")

        self._forward = _Lists(load(FORWARD_BOUNDS_FILE), load(FORWARD_ENTRIES_FILE))
        if not os.path.isfile(os.path.join(index_dir, DOC_INFOS_FILE)):
            raise ValueError(f"{index_dir} has no {DOC_INFOS_FILE}: an index of an older format; rebuild it")
        self._doc_infos = load(DOC_INFOS_FILE)
        check_doc_infos_dtype(self._doc_infos)
        names = self._doc_infos["name"]
        self._doc_names = _DocNames(np.array(names) if names_in_memory else names)
        self._avg_chars_per_word: Dict[Tuple[int, int], float] = {}
        self.df = np.load(os.path.join(index_dir, DF_FILE), mmap_mode=None if df_in_memory else "r")
        self._heads = load(HEADS_FILE)
        self._head_blocks = np.load(os.path.join(index_dir, HEAD_BLOCKS_FILE))
        n_fps = len(self.df)

        # The hash table is optional once the singletons are dropped (see the module docstring).
        self.fingerprints: Optional[np.ndarray] = None
        self._fingerprint_blocks: Optional[np.ndarray] = None
        if os.path.isfile(os.path.join(index_dir, FINGERPRINTS_FILE)):
            self.fingerprints = load(FINGERPRINTS_FILE)
            self._fingerprint_blocks = np.load(os.path.join(index_dir, FINGERPRINT_BLOCKS_FILE))
            if len(self.fingerprints) != n_fps:
                raise ValueError("df and fingerprints disagree on the number of fingerprints")
        elif self._min_df < 2:
            raise ValueError(f"{index_dir} keeps every fingerprint (min_df = 1) but has no {FINGERPRINTS_FILE}")

        if len(self._forward) != len(self._doc_names):
            raise ValueError("forward index and document names disagree on the number of documents")
        if len(self._head_blocks) != -(-n_fps // HEAD_BLOCK) + 1 or self._head_blocks[-1] != len(self._heads):
            raise ValueError("head_blocks does not match heads and df")

    # ------------------------------------------------------------------ metadata

    def get_metadata(self) -> dict:
        """Fingerprint parameters the index was built with (see ``Winnower.to_metadata``)."""
        return dict(self._meta)

    @property
    def K(self) -> int:
        """Head length."""
        return self._k

    @property
    def min_df(self) -> int:
        """Smallest document frequency the index keeps: 1 if it holds every fingerprint
        of its corpus, 2 if the singletons were dropped (see the module docstring)."""
        return self._min_df

    @property
    def num_documents(self) -> int:
        return len(self._doc_names)

    @property
    def num_fingerprints(self) -> int:
        return len(self.df)

    @property
    def num_entries(self) -> int:
        """Total number of forward entries."""
        return len(self._forward.data)

    @property
    def num_shared_fingerprints(self) -> int:
        """Number of fingerprints occurring in at least two documents."""
        return self.num_fingerprints if self._min_df >= 2 else int(np.count_nonzero(np.asarray(self.df) >= 2))

    # ----------------------------------------------------------------- documents

    def doc_name(self, doc_id: int) -> str:
        return self._doc_names[doc_id]

    def doc_names(self, doc_ids: Sequence[int]) -> List[str]:
        """The names of several doc ids at once (one fancy-indexing read)."""
        return self._doc_names.names(np.asarray(doc_ids, dtype=np.int64))

    def doc_id(self, name: str) -> int:
        """Doc id of ``name`` (``KeyError`` if absent); a binary search over the
        hashes of the stored names."""
        return self._doc_names.doc_id(name)

    @property
    def corpus_files(self) -> List[str]:
        """The corpus files the documents were indexed from, as given to the indexer
        (the ``file`` of a document location indexes this list)."""
        return list(self._corpus_files)

    def doc_locations(self, doc_ids: Sequence[int]) -> np.ndarray:
        """The ``LOCATION_DTYPE`` records ``(file, offset, length)`` of several doc
        ids: where each document's JSONL line is in its corpus file (see the module
        docstring); ``file`` is ``NO_FILE`` when the index did not record it."""
        ids = np.asarray(doc_ids, dtype=np.int64)
        infos = self._doc_infos[ids]
        locations = np.empty(len(ids), dtype=LOCATION_DTYPE)
        for field in LOCATION_DTYPE.names:
            locations[field] = infos[field]
        return locations

    def doc_location(self, doc_id: int) -> Optional[Tuple[str, int, int]]:
        """``(corpus file, byte offset, byte length)`` of the JSONL line of a document
        in the decompressed corpus file, or None if the index did not record it."""
        info = self._doc_infos[doc_id]
        file = int(info["file"])
        if file == NO_FILE:
            return None
        return self._corpus_files[file], int(info["offset"]), int(info["length"])

    def retrieve_docs(self, names: Sequence[str]) -> List[Dict[str, Any]]:
        """Read the documents ``names`` back from their corpus files (parsed JSON
        lines, normalised to have ``"id"`` and ``"text"``), in the order given.  The
        reads are grouped by file and sorted by offset; each costs the decompression
        of one block of a seekable corpus file (see ``utils.read_lines_at``).
        ``KeyError`` for a name the index does not hold, ``ValueError`` for one
        whose location it did not record."""
        return self.retrieve_docs_by_id([self.doc_id(name) for name in names])

    def retrieve_docs_by_id(self, doc_ids: Sequence[int], all_fields: bool = False) -> List[Dict[str, Any]]:
        """:meth:`retrieve_docs` on internal document ids.  ``all_fields`` keeps the
        fields of the JSON lines that ``utils.normalise_json`` drops by default."""
        locations = self.doc_locations(doc_ids)
        by_file: Dict[int, List[int]] = {}
        for k, file in enumerate(locations["file"].tolist()):
            if file == NO_FILE:
                raise ValueError(f"the index did not record the corpus location of {self.doc_name(int(doc_ids[k]))!r}")
            by_file.setdefault(file, []).append(k)
        docs: List[Optional[Dict[str, Any]]] = [None] * len(doc_ids)
        for file, ks in by_file.items():
            spans = [(int(locations["offset"][k]), int(locations["length"][k])) for k in ks]
            for k, line in zip(ks, utils.read_lines_at(self._corpus_files[file], spans)):
                docs[k] = utils.normalise_json(orjson.loads(line), all_fields=all_fields)
        return docs  # type: ignore[return-value]

    def retrieve_doc(self, name: str) -> Dict[str, Any]:
        """Read the document ``name`` back from its corpus file (see :meth:`retrieve_docs`)."""
        return self.retrieve_docs([name])[0]

    def text_lengths(self, doc_ids: Optional[Sequence[int]] = None) -> np.ndarray:
        """The lengths in characters of the texts of several doc ids (default: every
        document, by id), read back from the corpus files (the index itself only
        records the length of the JSONL lines, metadata included).  The documents are
        read in the order of the corpus, ``TEXT_CHUNK`` at a time, so that the whole
        corpus costs about one decompression and no text is kept in memory; a few
        scattered documents cost one block decompression each.  ``ValueError`` for a
        document whose location the index did not record."""
        ids = np.arange(self.num_documents) if doc_ids is None else np.asarray(doc_ids, dtype=np.int64)
        locations = self.doc_locations(ids)
        order = np.lexsort((locations["offset"], locations["file"]))
        lengths = np.empty(len(ids), dtype=np.int64)
        for start in range(0, len(ids), TEXT_CHUNK):
            chunk = order[start : start + TEXT_CHUNK]
            lengths[chunk] = [len(doc["text"]) for doc in self.retrieve_docs_by_id(ids[chunk])]
        return lengths

    def get_avg_chars_per_word(self, nb_docs: int = 100, seed: int = 0) -> float:
        """Average number of characters per word of the indexed texts (see
        ``utils.avg_chars_per_word``), estimated on ``nb_docs`` documents drawn at
        random with a fixed ``seed`` and read back from the corpus files (see
        :meth:`retrieve_docs_by_id`); cached per ``(nb_docs, seed)``.  ``ValueError``
        if the index did not record where its documents are."""
        if nb_docs < 1:
            raise ValueError("nb_docs must be at least 1")
        key = (nb_docs, seed)
        if key not in self._avg_chars_per_word:
            rng = np.random.default_rng(seed)
            doc_ids = np.sort(rng.choice(self.num_documents, size=min(nb_docs, self.num_documents), replace=False))
            docs = self.retrieve_docs_by_id(doc_ids)
            self._avg_chars_per_word[key] = utils.avg_chars_per_word(doc["text"] for doc in docs)
        return self._avg_chars_per_word[key]

    # -------------------------------------------------------------- fingerprints

    @property
    def has_fingerprint_hashes(self) -> bool:
        """Whether the index holds the hash table (``fingerprints`` and the hash
        lookup); an index with the singletons dropped may have been written without it."""
        return self.fingerprints is not None

    def fingerprint_ids(self, hashes: np.ndarray) -> np.ndarray:
        """Fingerprint ids of uint64 hashes, ``-1`` where a hash is not indexed.

        A plain binary search over a memory-mapped vocabulary of many GB touches
        ~30 random pages per query; here the in-RAM ``fingerprint_blocks`` locate the
        block of each query, and only that block is read and searched.
        """
        if self.fingerprints is None:
            raise ValueError(
                f"{self.index_dir} was written without its fingerprint hashes (fingerprint_hashes=False): "
                "hashes cannot be looked up"
            )
        queries = np.asarray(hashes, dtype=np.uint64)
        n = len(self.fingerprints)
        if n == 0 or len(queries) == 0:
            return np.full(len(queries), -1, dtype=np.int64)
        blocks = np.maximum(np.searchsorted(self._fingerprint_blocks, queries, side="right") - 1, 0)
        ids = np.empty(len(queries), dtype=np.int64)
        for b in np.unique(blocks).tolist():
            start = b * FINGERPRINT_BLOCK
            block = self.fingerprints[start : start + FINGERPRINT_BLOCK]
            group = np.flatnonzero(blocks == b)
            ids[group] = start + np.searchsorted(block, queries[group])
        # Clip first so the gather is always in bounds, then check for an exact hit.
        clipped = np.minimum(ids, n - 1)
        found = (ids < n) & (self.fingerprints[clipped] == queries)
        return np.where(found, clipped, -1)

    # --------------------------------------------------------------------- heads

    def head_offsets(self, fp_ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        """``(offset, length)`` in ``heads.npy`` of the head of each fingerprint id
        (``num_fingerprints`` is accepted, as the end of the array, length 0)."""
        ids = np.asarray(fp_ids, dtype=np.int64)
        order = np.argsort(ids, kind="stable")
        offsets, lengths = np.empty(len(ids), np.int64), np.empty(len(ids), np.int64)
        offsets[order], lengths[order] = _head_offsets(ids[order], np.asarray(self.df), self._head_blocks, self._k)
        return offsets, lengths

    def heads(self, fp_id: int) -> np.ndarray:
        """The ``min(df, K)`` smallest ids of the documents containing ``fp_id``, increasing."""
        (offset,), (length,) = self.head_offsets([fp_id])
        return np.array(self._heads[offset : offset + length])

    def heads_flat(self, fp_ids: Sequence[int], head_length: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """The heads of several fingerprints concatenated in disk order, each cut to
        its first ``head_length`` entries, with the position in ``fp_ids`` of the
        fingerprint every entry belongs to: ``(entries, owner)``."""
        offsets, lengths = self.head_offsets(fp_ids)
        if head_length is not None:
            lengths = np.minimum(lengths, head_length)
        order = np.argsort(offsets, kind="stable")
        offsets, lengths = offsets[order], lengths[order]
        owner = np.repeat(order, lengths)
        # Entry i of the concatenation lies at offsets[o] + (i - start of o's run).
        starts = np.cumsum(lengths) - lengths
        where = np.arange(len(owner)) + np.repeat(offsets - starts, lengths)
        return self._heads[where], owner

    def heads_batch(self, fp_ids: Sequence[int]) -> List[np.ndarray]:
        """:meth:`heads` of several fingerprints, read in disk order."""
        ids = np.asarray(fp_ids, dtype=np.int64)
        if not len(ids):
            return []
        entries, owner = self.heads_flat(ids)
        order = np.argsort(owner, kind="stable")
        bounds = np.searchsorted(owner[order], np.arange(1, len(ids)))
        return np.split(entries[order], bounds)

    def head_range(self, lo: int, hi: int) -> np.ndarray:
        """The concatenated heads of the fingerprint ids in ``[lo, hi)`` (a view on the
        memory-mapped array)."""
        (start, end), _ = self.head_offsets([lo, hi])
        return self._heads[start:end]

    # ------------------------------------------------------------- forward index

    def forward(self, doc_id: int) -> np.ndarray:
        """``FORWARD_DTYPE`` entries ``(fp, position)`` of a document, by position."""
        return unpack_entries(self._forward.get(doc_id))

    def forward_batch(self, doc_ids: Sequence[int]) -> List[np.ndarray]:
        """:meth:`forward` of several documents, read in disk order."""
        return [unpack_entries(packed) for packed in self._forward.get_batch(doc_ids)]

    # ------------------------------------------------------------------ lifetime

    def close(self) -> None:
        """Nothing to release: the memory maps go with the object.  Kept so that an
        index can be used as a context manager."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -------------------------------------------------------------------- writer

    @staticmethod
    def save(
        index_dir: str,
        meta: dict,
        doc_names: Union[Sequence[str], np.ndarray],
        fingerprints: np.ndarray,
        forward_bounds: np.ndarray,
        forward_entries: np.ndarray,
        df: np.ndarray,
        heads: np.ndarray,
        k: int,
        min_df: int = 1,
        fingerprint_hashes: bool = True,
        doc_locations: Optional[np.ndarray] = None,
        corpus_files: Sequence[str] = (),
    ) -> None:
        """Write prepared arrays as an index directory, validating them and deriving
        the block arrays.

        ``doc_names``, by doc id, must be in doc id order (see :func:`doc_name_order`;
        strings or a fixed-width bytes array).  ``forward_entries`` is a
        ``FORWARD_DTYPE`` array (packed on disk); ``heads`` the flat concatenation of
        the ``min(df, k)`` head entries of every fingerprint id.  ``df`` must be at
        least ``min_df`` throughout, and only an index with ``min_df >= 2`` may leave
        out the hash table (``fingerprint_hashes=False``; ``fingerprints`` still
        defines the ids).  ``doc_locations``, by doc id, are ``LOCATION_DTYPE``
        records whose ``file`` indexes ``corpus_files`` (or is ``NO_FILE``); without
        them, the locations are recorded as unknown.
        """
        meta = winnower.Winnower.from_metadata(meta).to_metadata()
        doc_infos = encode_doc_infos(doc_names, doc_locations, len(corpus_files))
        doc_names = doc_infos["name"]
        check_doc_name_order(doc_names)
        fingerprints = np.ascontiguousarray(fingerprints, dtype=np.uint64)
        forward_bounds = np.ascontiguousarray(forward_bounds, dtype=np.uint64)
        forward_entries = np.ascontiguousarray(forward_entries, dtype=FORWARD_DTYPE)
        df = np.ascontiguousarray(df, dtype=DF_DTYPE)
        heads = np.ascontiguousarray(heads, dtype=DOC_ID_DTYPE)
        n_docs, n_fps = len(doc_names), len(fingerprints)
        if k < 1:
            raise ValueError("the head length k must be at least 1")
        if min_df < 1:
            raise ValueError("min_df must be at least 1")
        if not fingerprint_hashes and min_df < 2:
            raise ValueError("an index keeping every fingerprint (min_df = 1) cannot leave out its fingerprint hashes")
        if n_fps > MAX_FP_ID:
            raise ValueError(f"at most {MAX_FP_ID} fingerprints ({FP_BITS}-bit ids)")
        if n_fps > 1 and not np.all(fingerprints[1:] > fingerprints[:-1]):
            raise ValueError("fingerprints must be sorted and unique")
        _check_bounds("forward_bounds", forward_bounds, n_docs, len(forward_entries))
        if len(forward_entries) and forward_entries["fp"].max() >= n_fps:
            raise ValueError("forward_entries refer to a fingerprint id beyond fingerprints")
        if len(df) != n_fps:
            raise ValueError(f"df must have one entry per fingerprint ({n_fps})")
        check_heads(df, heads, k, n_docs, min_df)
        packed = pack_entries(forward_entries["fp"], forward_entries["position"])

        os.makedirs(index_dir, exist_ok=True)

        def save(name, array):
            np.save(os.path.join(index_dir, name), array)

        if fingerprint_hashes:
            save(FINGERPRINTS_FILE, fingerprints)
            save(FINGERPRINT_BLOCKS_FILE, fingerprints[::FINGERPRINT_BLOCK])
        save(FORWARD_BOUNDS_FILE, forward_bounds)
        save(FORWARD_ENTRIES_FILE, packed)
        save(DOC_INFOS_FILE, doc_infos)
        save(DF_FILE, df)
        save(HEADS_FILE, heads)
        save(HEAD_BLOCKS_FILE, head_blocks(df, k))
        write_meta(index_dir, meta, k, min_df, corpus_files)




# ---------------------------------------------------------------------------
# Packed forward entries
# ---------------------------------------------------------------------------


def pack_entries(fp_ids: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Pack fingerprint ids and character offsets into ``ENTRY_DTYPE`` words."""
    fp_ids = np.asarray(fp_ids, dtype=np.uint64)
    positions = np.asarray(positions, dtype=np.uint64)
    if len(fp_ids) and (fp_ids.max() > MAX_FP_ID or positions.max() > MAX_POSITION):
        raise ValueError(f"fingerprint ids must fit {FP_BITS} bits and positions {POSITION_BITS} bits")
    return (fp_ids << np.uint64(POSITION_BITS)) | positions


def unpack_entries(packed: np.ndarray) -> np.ndarray:
    """``FORWARD_DTYPE`` view ``(fp, position)`` of packed entries."""
    packed = np.asarray(packed, dtype=np.uint64)
    out = np.empty(len(packed), dtype=FORWARD_DTYPE)
    out["fp"] = packed >> np.uint64(POSITION_BITS)
    out["position"] = packed & np.uint64(MAX_POSITION)
    return out


def entry_fp_ids(packed: np.ndarray) -> np.ndarray:
    """The fingerprint ids of packed entries."""
    return np.asarray(packed, dtype=np.uint64) >> np.uint64(POSITION_BITS)


def replace_fp_ids(packed: np.ndarray, fp_ids: np.ndarray) -> np.ndarray:
    """Packed entries with their fingerprint ids replaced, positions kept."""
    return (np.asarray(fp_ids, dtype=np.uint64) << np.uint64(POSITION_BITS)) | (
        np.asarray(packed, dtype=np.uint64) & np.uint64(MAX_POSITION)
    )


# ---------------------------------------------------------------------------
# Helpers shared with the builder
# ---------------------------------------------------------------------------


def write_meta(index_dir: str, meta: dict, k: int, min_df: int, corpus_files: Sequence[str] = ()) -> None:
    """Write ``meta.json`` (last: its presence marks a complete index directory)."""
    with open(os.path.join(index_dir, META_FILE), "w", encoding="utf-8") as f:
        json.dump(
            {**meta, META_HEADS_KEY: int(k), META_MIN_DF_KEY: int(min_df), META_CORPUS_FILES_KEY: [str(p) for p in corpus_files]},
            f,
        )


def read_meta(index_dir: str) -> Tuple[dict, int, int]:
    """``(winnower metadata, K, min_df)`` of an index directory."""
    meta = _load_meta(index_dir)
    return winnower.Winnower.from_metadata(meta).to_metadata(), int(meta[META_HEADS_KEY]), int(meta[META_MIN_DF_KEY])


def read_corpus_files(index_dir: str) -> List[str]:
    """The ``"corpus_files"`` list of an index directory's ``meta.json``."""
    return [str(p) for p in _load_meta(index_dir).get(META_CORPUS_FILES_KEY, [])]


def _load_meta(index_dir: str) -> dict:
    with open(os.path.join(index_dir, META_FILE), "r", encoding="utf-8") as f:
        meta = json.load(f)
    if META_HEADS_KEY not in meta or META_MIN_DF_KEY not in meta:
        raise ValueError(f"{index_dir} is an index of an older format: rebuild it")
    return meta


def head_lengths(df: np.ndarray, k: int) -> np.ndarray:
    """``min(df, k)``, the number of head entries of each fingerprint, as int64."""
    return np.minimum(np.asarray(df, dtype=np.int64), k)


def head_blocks(df: np.ndarray, k: int) -> np.ndarray:
    """The ``head_blocks.npy`` array for ``df`` (read in large sequential chunks)."""
    n = len(df)
    chunk = HEAD_BLOCK * (1 << 16)
    blocks = np.empty(-(-n // HEAD_BLOCK) + 1, dtype=np.uint64)
    blocks[0] = 0
    total = 0
    for i in range(0, n, chunk):
        cumulative = np.cumsum(head_lengths(df[i : i + chunk], k))
        at_block_ends = cumulative[HEAD_BLOCK - 1 :: HEAD_BLOCK]
        first = i // HEAD_BLOCK + 1
        blocks[first : first + len(at_block_ends)] = total + at_block_ends
        total += int(cumulative[-1]) if len(cumulative) else 0
    blocks[-1] = total
    return blocks


@njit(cache=True, nogil=True)
def _head_offsets(ids: np.ndarray, df: np.ndarray, blocks: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """``(offset, length)`` of the heads of *increasing* fingerprint ids (see
    :meth:`ForwardIndex.head_offsets`): one pass over ``df``, resuming the running
    sum of head lengths from the start of each id's block."""
    n = len(ids)
    offsets = np.empty(n, np.int64)
    lengths = np.zeros(n, np.int64)
    block = -1
    offset = np.int64(0)  # offset of the head of fingerprint `summed`
    summed = 0
    for i in range(n):
        fid = ids[i]
        if fid == len(df):
            offsets[i] = blocks[-1]
            continue
        if fid // HEAD_BLOCK != block:
            block = fid // HEAD_BLOCK
            summed = block * HEAD_BLOCK
            offset = np.int64(blocks[block])
        while summed < fid:
            offset += min(np.int64(df[summed]), k)
            summed += 1
        offsets[i] = offset
        lengths[i] = min(np.int64(df[fid]), k)
    return offsets, lengths


def check_heads(df: np.ndarray, heads: np.ndarray, k: int, n_docs: int, min_df: int = 1) -> None:
    """Validate flat ``heads`` against ``df``: ``sum(min(df, k))`` entries, each head
    increasing and below ``n_docs``; ``df`` between ``min_df`` and ``n_docs``."""
    df = np.asarray(df)
    if len(df) and (df.min() < min_df or df.max() > n_docs):
        raise ValueError(f"df must lie between {min_df} and the number of documents")
    lens = head_lengths(df, k)
    if len(heads) != lens.sum():
        raise ValueError(f"heads must hold sum(min(df, k)) = {lens.sum()} entries, got {len(heads)}")
    if len(heads):
        if heads.max() >= n_docs:
            raise ValueError("heads must hold doc ids below n_docs")
        starts = np.zeros(len(heads), dtype=bool)
        starts[np.cumsum(lens)[:-1]] = True
        if np.any((heads[1:] <= heads[:-1]) & ~starts[1:]):
            raise ValueError("each head must be increasing")


def write_doc_infos(
    index_dir: str,
    doc_names: Union[Sequence[str], np.ndarray],
    doc_locations: Optional[np.ndarray] = None,
    n_files: Optional[int] = None,
) -> None:
    """Write ``doc_infos.npy``: the names (in doc id order, see :func:`doc_name_order`)
    with their locations (see :func:`encode_doc_infos`)."""
    doc_infos = encode_doc_infos(doc_names, doc_locations, n_files)
    check_doc_name_order(doc_infos["name"])
    np.save(os.path.join(index_dir, DOC_INFOS_FILE), doc_infos)


def doc_info_dtype(name_width: int) -> np.dtype:
    """The record dtype of ``doc_infos.npy``: a ``name`` of ``name_width`` bytes and
    the ``LOCATION_DTYPE`` fields."""
    return np.dtype([("name", f"S{name_width}")] + LOCATION_DTYPE.descr)


def encode_doc_infos(
    doc_names: Union[Sequence[str], np.ndarray],
    doc_locations: Optional[np.ndarray] = None,
    n_files: Optional[int] = None,
) -> np.ndarray:
    """The ``doc_infos`` records of documents: their names (see
    :func:`encode_doc_names`) and their ``LOCATION_DTYPE`` locations, which default
    to unknown (``NO_LOCATION``).  With ``n_files``, every known ``file`` must be
    smaller than it (an index into the corpus file list)."""
    names = encode_doc_names(doc_names)
    infos = np.empty(len(names), dtype=doc_info_dtype(names.dtype.itemsize))
    infos["name"] = names
    if doc_locations is None:
        infos["file"] = NO_FILE
        infos["offset"] = 0
        infos["length"] = 0
    else:
        doc_locations = np.asarray(doc_locations, dtype=LOCATION_DTYPE)
        if doc_locations.shape != (len(names),):
            raise ValueError(f"doc_locations must hold one record per document ({len(names)})")
        for field in LOCATION_DTYPE.names:
            infos[field] = doc_locations[field]
        files = infos["file"]
        if n_files is not None and np.any((files != NO_FILE) & (files >= n_files)):
            raise ValueError(f"document locations refer to a corpus file beyond the {n_files} listed")
    return infos


def check_doc_infos_dtype(doc_infos: np.ndarray) -> None:
    """Raise unless ``doc_infos`` is a 1-d array of :func:`doc_info_dtype` records."""
    names = doc_infos.dtype.names
    if doc_infos.ndim != 1 or names is None or set(names) != {"name", *LOCATION_DTYPE.names} or doc_infos.dtype["name"].kind != "S":
        raise ValueError(f"{DOC_INFOS_FILE} must be a 1-d array of (name, file, offset, length) records")


def encode_doc_name(name) -> bytes:
    """The UTF-8 encoding of a document name: at most ``MAX_DOC_NAME_BYTES`` bytes,
    and not ending with a NUL byte (indistinguishable from the padding on disk)."""
    encoded = str(name).encode("utf-8")
    if len(encoded) > MAX_DOC_NAME_BYTES:
        raise ValueError(f"document name of {len(encoded)} bytes exceeds {MAX_DOC_NAME_BYTES}: {str(name)[:60]!r}...")
    if encoded.endswith(b"\x00"):
        raise ValueError(f"document name ends with a NUL byte: {name!r}")
    return encoded


def encode_doc_names(names: Union[Sequence[str], np.ndarray]) -> np.ndarray:
    """Document names as a fixed-width bytes array ``S<W>``, ``W`` being the length
    of the longest encoding (at least 1); a bytes array is passed through."""
    if isinstance(names, np.ndarray) and names.dtype.kind == "S":
        if names.ndim != 1:
            raise ValueError("doc_names must be a 1-d array")
        if names.dtype.itemsize > MAX_DOC_NAME_BYTES:
            raise ValueError(f"doc_names wider than {MAX_DOC_NAME_BYTES} bytes")
        return np.ascontiguousarray(names)
    encoded = [encode_doc_name(name) for name in names]
    width = max((len(b) for b in encoded), default=1)
    return np.array(encoded, dtype=f"S{max(width, 1)}")


@njit(cache=True, nogil=True)
def _hash_name_rows(rows):
    """FNV-1a over the bytes of each row up to its last non-NUL byte, then fmix64."""
    n, width = rows.shape
    out = np.empty(n, dtype=np.uint64)
    for i in range(n):
        end = width
        while end > 0 and rows[i, end - 1] == 0:
            end -= 1
        value = np.uint64(0xCBF29CE484222325)
        for j in range(end):
            value ^= np.uint64(rows[i, j])
            value *= np.uint64(0x100000001B3)
        value ^= value >> np.uint64(33)
        value *= np.uint64(0xFF51AFD7ED558CCD)
        value ^= value >> np.uint64(33)
        value *= np.uint64(0xC4CEB9FE1A85EC53)
        value ^= value >> np.uint64(33)
        out[i] = value
    return out


def doc_name_hashes(names: np.ndarray) -> np.ndarray:
    """The 64-bit hash of every name of a fixed-width bytes array (padding excluded,
    so the hash does not depend on the width)."""
    names = np.ascontiguousarray(names)
    return _hash_name_rows(names.view(np.uint8).reshape(len(names), names.dtype.itemsize))


def doc_name_hash(name: bytes) -> int:
    """The 64-bit hash of one encoded name."""
    return int(doc_name_hashes(np.array([name], dtype=f"S{max(len(name), 1)}"))[0])


def doc_name_order(names: np.ndarray) -> np.ndarray:
    """The permutation putting a fixed-width bytes array of names in doc id order:
    by hash, ties (64-bit collisions, practically never) by name.  Equal names end
    up adjacent."""
    hashes = doc_name_hashes(names)
    order = np.argsort(hashes, kind="stable")
    sorted_hashes = hashes[order]
    tied = np.flatnonzero(sorted_hashes[1:] == sorted_hashes[:-1])
    if len(tied):
        for start in tied[np.concatenate(([True], np.diff(tied) > 1))].tolist():
            end = int(np.searchsorted(sorted_hashes, sorted_hashes[start], side="right"))
            run = order[start:end]
            order[start:end] = run[np.argsort(names[run], kind="stable")]
    return order


def check_doc_name_order(names: np.ndarray) -> None:
    """Raise unless the fixed-width ``names`` are in doc id order (equal names allowed)."""
    if len(names) > 1:
        hashes = doc_name_hashes(names)
        if np.any(hashes[1:] < hashes[:-1]) or np.any((hashes[1:] == hashes[:-1]) & (names[1:] < names[:-1])):
            raise ValueError("doc_names must be in doc id order: by name hash, then name (see doc_name_order)")


def _check_bounds(name: str, bounds: np.ndarray, n_lists: int, n_data: int) -> None:
    if len(bounds) != n_lists + 1:
        raise ValueError(f"{name} must have {n_lists + 1} entries, got {len(bounds)}")
    if bounds[0] != 0 or bounds[-1] != n_data:
        raise ValueError(f"{name} must start at 0 and end at {n_data}")
    if n_lists and np.any(bounds[1:] < bounds[:-1]):
        raise ValueError(f"{name} must be non-decreasing")


# ---------------------------------------------------------------------------
# Disk structures
# ---------------------------------------------------------------------------


class _Lists:
    """CSR-style lists: list ``i`` is ``data[bounds[i]:bounds[i + 1]]``."""

    def __init__(self, bounds: np.ndarray, data: np.ndarray):
        self.bounds = bounds
        self.data = data

    def __len__(self) -> int:
        return len(self.bounds) - 1

    def get(self, i: int) -> np.ndarray:
        return self.data[int(self.bounds[i]) : int(self.bounds[i + 1])]

    def get_batch(self, ids: Sequence[int]) -> List[np.ndarray]:
        """Lists ``ids``, in the order given; read in file order."""
        ids = np.asarray(ids, dtype=np.int64)
        results: List[Optional[np.ndarray]] = [None] * len(ids)
        for k in np.argsort(ids, kind="stable").tolist():
            results[k] = np.array(self.get(ids[k]))
        return results  # type: ignore[return-value]


class _DocNames:
    """doc id <-> name over the fixed-width name array.  The ids follow the name
    hashes, so a name is found by binary search, hashing the probed names."""

    def __init__(self, names: np.ndarray):
        if names.dtype.kind != "S" or names.ndim != 1:
            raise ValueError(f"the names of {DOC_INFOS_FILE} must be a 1-d fixed-width bytes array")
        self._names = names

    def __len__(self) -> int:
        return len(self._names)

    def __getitem__(self, i: int) -> str:
        return bytes(self._names[i]).decode("utf-8")

    def names(self, ids: np.ndarray) -> List[str]:
        """The names of an array of ids (``tolist`` strips the NUL padding)."""
        return [name.decode("utf-8") for name in self._names[ids].tolist()]

    def doc_id(self, name: str) -> int:
        try:
            target = encode_doc_name(name)
        except ValueError:
            raise KeyError(name) from None
        key = (doc_name_hash(target), target)
        lo, hi = 0, len(self._names)
        while lo < hi:
            mid = (lo + hi) // 2
            probe = bytes(self._names[mid])
            if (doc_name_hash(probe), probe) < key:
                lo = mid + 1
            else:
                hi = mid
        if lo < len(self._names) and bytes(self._names[lo]) == target:
            return lo
        raise KeyError(name)
