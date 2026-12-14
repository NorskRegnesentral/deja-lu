"""Reading the results of a clustering run (see ``deja_lu.clustering``): its edges and
its clusters, with the index the run was made from.

::

    with ClusteringResults.read_from_dir("my_edges") as results:
        print(results.describe())
        edges = results.get_edges("some-document")        # its edges, as doc1 or doc2 (dicts)
        for cluster in results.get_clusters("some-document"):  # the passages it shares (Cluster objects)
            print(cluster, cluster.member_names)
            members = cluster.get_members(include_texts=True)  # Member objects, representative first
        for cluster in results.iter_clusters(batch_size=1000):  # every cluster, streamed from disk
            ...
        cluster = results.get_cluster("c123_456")           # by id, e.g. from a feature record
        results.write_clusters("clusters.jsonl")             # input of the feature extractor

A **cluster** is a passage of a representative and the documents sharing it: the
edges of one ``doc1`` whose ``doc1`` spans overlap (transitively).  A
:class:`Cluster` holds its edges (internal ids) and its span in the representative;
its members (:class:`Member`: name, span, score and, on request, the exact span and
the texts) come from :meth:`Cluster.get_members`.

**Batches.**  The clusters streamed by :meth:`ClusteringResults.iter_clusters` (or
returned together by :meth:`ClusteringResults.get_clusters`) share a batch: what
their members need -- names, texts read back from the corpus, exact spans -- is
computed for the whole batch the first time one of its clusters asks for it, in one
grouped read.  Iterating without looking at the members costs no lookup at all;
looking at the members of every cluster costs one read per batch, not one per
cluster.  For interactive use (only a few clusters inspected), pass a small
``batch_size``, e.g. 1000, so that the first texts come quickly.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import orjson

from . import utils
from .clustering import (
    EDGE_DTYPE,
    EDGE_FIELDS,
    SORTED_BOUNDS_FILE,
    SORTED_FILE,
    ClusteringParams,
    DOC1_BLOCK,
    _chunks,
    _EdgeFiles,
    _is_current,
    _read_sorted_meta,
    read_run,
    sort_edges,
)
from .indexes import ForwardIndex

# The exact spans of an edge's passage, settled against the texts (utils.exact_bounds).
EXACT_DTYPE = np.dtype([(f"{side}_exact_{bound}", np.uint32) for side in ("doc1", "doc2") for bound in ("start", "end")])
EXACT_FIELDS = EXACT_DTYPE.names
TEXT_FIELDS = ("doc1_text", "doc2_text", "doc1_passage", "doc2_passage")
DESCRIBE_SAMPLE = 10_000_000  # edges at most behind the quantiles of ClusteringResults.describe
CLUSTER_ID = re.compile(r"c(\d+)_(\d+)")


# ---------------------------------------------------------------------------
# Clusters and their members
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Member:
    """A document of a cluster: its ``name``, the span ``[start, end)`` of the
    passage in it (recorded: from the first matched k-gram to the start of the last
    one), the ``score`` of its edge (the representative gets the largest of the
    cluster).  ``exact_start`` / ``exact_end`` (the exact span) and ``text`` /
    ``passage`` are set when asked for (:meth:`Cluster.get_members`); the passage
    is cut at the exact span when it was asked for, at the recorded one otherwise."""

    name: str
    start: int
    end: int
    score: float
    is_representative: bool
    exact_start: Optional[int] = None
    exact_end: Optional[int] = None
    text: Optional[str] = None
    passage: Optional[str] = None

    def to_dict(self) -> dict:
        """The member as an entry of the ``docs`` of a cluster record (see
        :meth:`Cluster.to_dict`): ``id``, ``start``, ``end``, ``score``, then the
        fields that were asked for."""
        d = {"id": self.name, "start": self.start, "end": self.end, "score": self.score}
        if self.exact_start is not None:
            d["exact_start"], d["exact_end"] = self.exact_start, self.exact_end
        if self.text is not None:
            d["text"], d["passage"] = self.text, self.passage
        return d


class Cluster:
    """A passage of a representative and the documents sharing it (see the module
    docstring).  Attributes: ``id`` (``c<representative id>_<start>``, stable across
    the methods of :class:`ClusteringResults`), ``representative_id`` (internal id),
    ``start`` / ``end`` (the span in the representative), ``score`` (the largest
    edge score) and ``edges`` (the :data:`EDGE_DTYPE` records of the other members,
    by ``(doc1_start, doc2)``).  ``len(cluster)`` is its number of documents,
    representative included; ``name in cluster`` tests membership."""

    __slots__ = ("_batch", "_index", "_a", "_b", "id", "representative_id", "start", "end", "score")

    def __init__(self, batch: "_Batch", index: int):
        self._batch, self._index = batch, index
        self._a, self._b = int(batch.starts[index]), int(batch.ends[index])
        self.representative_id = int(batch.edges["doc1"][self._a])
        self.start, self.end = int(batch.edges["doc1_start"][self._a]), int(batch.cluster_end[index])
        self.score = float(batch.cluster_score[index])
        self.id = f"c{self.representative_id}_{self.start}"

    @property
    def edges(self) -> np.ndarray:
        return self._batch.edges[self._a : self._b]

    @property
    def size(self) -> int:
        """Number of documents, representative included."""
        return self._b - self._a + 1

    def __len__(self) -> int:
        return self.size

    @property
    def representative(self) -> str:
        return self._batch.representative_names()[self._index]

    @property
    def member_names(self) -> List[str]:
        """Names of the documents of the cluster, representative first."""
        return [self.representative] + self._batch.member_names()[self._a : self._b]

    def __contains__(self, name: object) -> bool:
        return name in self.member_names

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Cluster) and self.id == other.id and np.array_equal(self.edges, other.edges)

    def __hash__(self) -> int:
        return hash(self.id)

    def __repr__(self) -> str:
        return f"Cluster({self.id}: {self.representative} [{self.start}, {self.end}), {self.size} documents)"

    def get_members(self, include_exact_bounds: bool = False, include_texts: bool = False) -> List[Member]:
        """The documents of the cluster, representative first, then the others by
        ``(start in the representative, id)``.  ``include_exact_bounds`` settles the
        exact span of the passage in every document (``utils.exact_bounds``: token by
        token in lock-step in the two texts, up to the first difference; the
        representative's covers those of all its edges); ``include_texts`` adds the
        texts and the passages.  Both read the documents back from the corpus, for the
        whole batch of the cluster at once (see the module docstring)."""
        edges, batch = self.edges, self._batch
        names = batch.member_names()[self._a : self._b]
        exact = batch.exact()[self._a : self._b] if include_exact_bounds else None
        texts = batch.texts() if include_texts else None
        spans = [(self.start, self.end)] + list(zip(edges["doc2_start"].tolist(), edges["doc2_end"].tolist()))
        exact_spans: List[Tuple[Optional[int], Optional[int]]] = [(None, None)] * len(spans)
        if exact is not None:
            exact_spans = [(int(exact["doc1_exact_start"].min()), int(exact["doc1_exact_end"].max()))] + _spans(edges, exact, "doc2")
        ids = [self.representative_id] + edges["doc2"].tolist()
        scores = [self.score] + edges["score"].tolist()
        members = []
        for k, (name, doc_id, (s, e), (xs, xe), score) in enumerate(zip([self.representative] + names, ids, spans, exact_spans, scores)):
            text = passage = None
            if texts is not None:
                text = texts[doc_id]
                passage = text[xs:xe] if exact is not None else text[s:e]
            members.append(Member(name, s, e, score, k == 0, xs, xe, text, passage))
        return members

    def to_dict(self, include_exact_bounds: bool = False, include_texts: bool = False) -> dict:
        """The cluster as a JSON-able record ``{"id", "representative", "start",
        "end", "docs": [...]}``, ``docs`` being its members (:meth:`Member.to_dict`,
        options as in :meth:`get_members`): the input format of
        ``deja_lu.feature_extractor`` (see :meth:`ClusteringResults.write_clusters`)."""
        docs = [m.to_dict() for m in self.get_members(include_exact_bounds, include_texts)]
        return {"id": self.id, "representative": self.representative, "start": self.start, "end": self.end, "docs": docs}


class _Batch:
    """Consecutive clusters (their edges, sorted by ``(doc1, doc1_start, doc2)`` and
    holding every edge of their representatives over the spans they cover) and what
    their members need, computed for the whole batch on first request."""

    def __init__(self, results: "ClusteringResults", edges: np.ndarray):
        self.results, self.edges = results, edges
        self.starts, self.ends = _cluster_bounds(edges)
        if len(self.starts):
            self.cluster_end = np.maximum.reduceat(edges["doc1_end"], self.starts)
            self.cluster_score = np.maximum.reduceat(edges["score"], self.starts)
        self._representative_names: Optional[List[str]] = None
        self._member_names: Optional[List[str]] = None
        self._texts: Optional[Dict[int, str]] = None
        self._exact: Optional[np.ndarray] = None

    def clusters(self) -> List[Cluster]:
        return [Cluster(self, i) for i in range(len(self.starts))]

    def representative_names(self) -> List[str]:
        if self._representative_names is None:
            self._representative_names = self.results.index.doc_names(self.edges["doc1"][self.starts])
        return self._representative_names

    def member_names(self) -> List[str]:
        if self._member_names is None:
            self._member_names = self.results.index.doc_names(self.edges["doc2"])
        return self._member_names

    def texts(self) -> Dict[int, str]:
        if self._texts is None:
            self._texts = self.results._texts(np.concatenate([self.edges["doc1"], self.edges["doc2"]]))
        return self._texts

    def exact(self) -> np.ndarray:
        if self._exact is None:
            self._exact = self.results._settle(self.edges, self.texts())
        return self._exact


# ---------------------------------------------------------------------------
# The reader of a run
# ---------------------------------------------------------------------------


class ClusteringResults:
    """A clustering run read back with the index it was made from (see the module
    docstring for an example).

    Nothing is loaded in memory but the document names (``names_in_memory``, about
    32 bytes per document of the index, which makes every name lookup free): the
    edges are read from memory-mapped files, those of a document as ``doc2`` from
    the records of its range, those of a representative (``doc1``) from the copy of
    the edges sorted by representative (``clustering.sort_edges``), which is written
    on first use if it is missing or out of date.  The run is read as it was when
    opened (the ranges completed then).

    An **edge** is a dictionary with the fields of ``clustering.EDGE_DTYPE``
    (``doc1`` the earlier document, the representative of the passage, ``doc2`` the
    later one), with document *names* instead of ids.  :attr:`edges` is the sorted
    copy itself: a memory-mapped ``EDGE_DTYPE`` array of internal ids (36 bytes per
    edge).  Clusters are :class:`Cluster` objects (see the module docstring).

    **Exact bounds and texts of edges.**  The recorded spans run from the first
    matched k-gram to the start of the last one.  :meth:`get_edges` and
    :meth:`iter_all_edges` take two options, which read the documents involved back
    from the corpus (``ForwardIndex.retrieve_docs``, one grouped read per call or
    batch; the index must have recorded the document locations):
    ``include_exact_bounds`` extends each span to the exact passage
    (``utils.exact_bounds``), adding the ``doc1_exact_start``, ``doc1_exact_end``,
    ``doc2_exact_start``, ``doc2_exact_end`` fields; ``include_texts`` adds the
    texts and the passages themselves (``doc1_text``, ``doc2_text``,
    ``doc1_passage``, ``doc2_passage``), the passage being cut at the exact bounds
    when these were asked for, at the recorded ones otherwise.  For clusters, the
    same options are those of :meth:`Cluster.get_members`.
    """

    def __init__(self, out_dir: str, index: ForwardIndex, params: ClusteringParams, owns_index: bool = True):
        self.out_dir = out_dir
        self.index = index
        self.params = params
        self._owns_index = owns_index
        self._files = _EdgeFiles()
        self._load_chunks()
        self._sorted: Optional[np.ndarray] = None
        self._bounds: Optional[np.ndarray] = None
        self._block_size = DOC1_BLOCK

    @classmethod
    def read_from_dir(cls, out_dir: str, index_dir: Optional[str] = None, names_in_memory: bool = True) -> "ClusteringResults":
        """Open the run of ``out_dir`` and the index recorded in its ``params.json``
        (``index_dir`` overrides it, e.g. for an index that has moved).
        ``names_in_memory`` loads the document names of the index in memory (see the
        class docstring); pass False to keep them memory-mapped."""
        recorded, params = read_run(out_dir)
        index_dir = index_dir or recorded
        if not os.path.isdir(index_dir):
            raise ValueError(f"The index of {out_dir} is not at {index_dir}: pass index_dir=<its directory>")
        return cls(out_dir, ForwardIndex(index_dir, names_in_memory=names_in_memory), params)

    @property
    def index_dir(self) -> str:
        return self.index.index_dir

    def close(self) -> None:
        self._sorted = None
        self._files = _EdgeFiles()
        if self._owns_index:
            self.index.close()

    def __enter__(self) -> "ClusteringResults":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------- edges

    def _load_chunks(self) -> None:
        """The records of every completed range: ``{range: (file, offset, n_edges)}``."""
        self._chunk_list = _chunks(self.out_dir)
        self._chunks = {r: (path, offset, n) for r, path, offset, n in self._chunk_list}

    def _ensure_sorted(self) -> None:
        """Map the sorted copy of the edges, after writing it if it is missing or
        does not hold the ranges of the run."""
        if self._sorted is not None:
            return
        meta = _read_sorted_meta(self.out_dir)
        if not _is_current(meta, self._chunk_list):
            print(f"Sorting the edges of {self.out_dir} by representative (once).", flush=True)
            sort_edges(self.out_dir)
            self._load_chunks()
            meta = _read_sorted_meta(self.out_dir)
        self._block_size = int(meta["block_size"])
        self._bounds = np.load(os.path.join(self.out_dir, SORTED_BOUNDS_FILE))
        path = os.path.join(self.out_dir, SORTED_FILE)
        self._sorted = np.load(path, mmap_mode="r") if meta["n_edges"] else np.empty(0, dtype=EDGE_DTYPE)

    @property
    def edges(self) -> np.ndarray:
        """Every edge, sorted by ``(doc1, doc1_start, doc2)``: the memory-mapped
        ``EDGE_DTYPE`` array of ``by_doc1.npy`` (internal ids)."""
        self._ensure_sorted()
        return self._sorted

    def _as_doc1(self, doc_id: int) -> np.ndarray:
        """The edges of which ``doc_id`` is doc1, by ``(doc1_start, doc2)`` (a copy)."""
        self._ensure_sorted()
        b = doc_id // self._block_size
        if b + 1 >= len(self._bounds):
            return np.empty(0, dtype=EDGE_DTYPE)
        block = self._sorted[self._bounds[b] : self._bounds[b + 1]]
        return np.array(block[_run(block["doc1"], doc_id)])

    def _as_doc2(self, doc_id: int) -> np.ndarray:
        """The edges of which ``doc_id`` is doc2, by ``(doc2_start, doc1)`` (a copy),
        from the records of its range."""
        chunk = self._chunks.get(doc_id // self.params.range_size)
        if chunk is None:
            return np.empty(0, dtype=EDGE_DTYPE)
        edges = self._files.view(*chunk)
        return np.array(edges[_run(edges["doc2"], doc_id)])

    def _doc1_batches(self, batch_size: int) -> Iterator[np.ndarray]:
        """Consecutive slices (copies) of about ``batch_size`` sorted edges, each
        extended to the last edge of its last representative."""
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self._ensure_sorted()
        edges, n = self._sorted, len(self._sorted)
        start = 0
        while start < n:
            end = min(start + batch_size, n)
            if end < n:
                last = int(edges["doc1"][end - 1])
                block_end = int(self._bounds[last // self._block_size + 1])  # the edges of a representative lie in its block
                end += _run(edges["doc1"][end:block_end], last).stop
            yield np.array(edges[start:end])
            start = end

    def _records(self, edges: np.ndarray, exact: Optional[np.ndarray] = None, texts: Optional[Dict[int, str]] = None) -> List[dict]:
        """The dictionaries of ``EDGE_DTYPE`` records, with document names; with
        the matching :data:`EXACT_DTYPE` records and/or the texts of the documents
        (by id), the exact-bound and text fields too (see the class docstring)."""
        fields: Dict[str, list] = {side: self.index.doc_names(edges[side]) for side in ("doc1", "doc2")}
        for field in EDGE_FIELDS[2:]:
            fields[field] = edges[field].tolist()
        if exact is not None:
            for field in EXACT_FIELDS:
                fields[field] = exact[field].tolist()
        if texts is not None:
            for side in ("doc1", "doc2"):
                fields[f"{side}_text"] = [texts[d] for d in edges[side].tolist()]
            for side in ("doc1", "doc2"):
                spans = _spans(edges, exact, side)
                fields[f"{side}_passage"] = [texts[d][s:e] for d, (s, e) in zip(edges[side].tolist(), spans)]
        keys = list(fields)
        return [dict(zip(keys, values)) for values in zip(*fields.values())]

    def get_edges(self, doc_name: str, include_exact_bounds: bool = False, include_texts: bool = False) -> List[dict]:
        """The edges of a document (as doc1 or doc2), ordered by ``(doc1,
        doc1_start, doc2)`` (options: see the class docstring)."""
        doc_id = self.index.doc_id(doc_name)
        edges = np.concatenate([self._as_doc1(doc_id), self._as_doc2(doc_id)])
        edges = edges[np.lexsort((edges["doc2"], edges["doc1_start"], edges["doc1"]))]
        return self._records(edges, *self._extras(edges, include_exact_bounds, include_texts))

    def iter_all_edges(
        self, batch_size: int = 100_000, include_exact_bounds: bool = False, include_texts: bool = False
    ) -> Iterator[dict]:
        """Every edge, ordered by ``(doc1, doc1_start, doc2)``, read from disk
        about ``batch_size`` edges at a time (options: see the class docstring; the
        texts are read per batch)."""
        for batch in self._doc1_batches(batch_size):
            yield from self._records(batch, *self._extras(batch, include_exact_bounds, include_texts))

    # ------------------------------------------------------ exact bounds, texts

    def _extras(
        self, edges: np.ndarray, include_exact_bounds: bool, include_texts: bool
    ) -> Tuple[Optional[np.ndarray], Optional[Dict[int, str]]]:
        """``(exact spans, texts)`` of ``edges`` for the two options: an
        :data:`EXACT_DTYPE` array aligned with ``edges`` or None, a ``{doc id:
        text}`` dictionary or None.  One grouped read of the corpus."""
        if not (include_exact_bounds or include_texts):
            return None, None
        texts = self._texts(np.concatenate([edges["doc1"], edges["doc2"]]))
        exact = self._settle(edges, texts) if include_exact_bounds else None
        return exact, texts if include_texts else None

    def _texts(self, doc_ids: np.ndarray) -> Dict[int, str]:
        """The texts of documents, read back from the corpus in one grouped read."""
        ids = np.unique(np.asarray(doc_ids, dtype=np.int64)).tolist()
        return {d: doc["text"] for d, doc in zip(ids, self.index.retrieve_docs_by_id(ids))}

    @staticmethod
    def _settle(edges: np.ndarray, texts: Dict[int, str]) -> np.ndarray:
        """The exact spans of ``edges`` (:data:`EXACT_DTYPE`), from the texts of
        their documents (``utils.exact_bounds``)."""
        exact = np.empty(len(edges), dtype=EXACT_DTYPE)
        for k, e in enumerate(edges):
            exact[k] = utils.exact_bounds(
                texts[int(e["doc1"])], texts[int(e["doc2"])],
                int(e["doc1_start"]), int(e["doc1_end"]), int(e["doc2_start"]), int(e["doc2_end"]),
            )
        return exact

    # ---------------------------------------------------------------- clusters

    def iter_clusters(self, batch_size: int = 100_000) -> Iterator[Cluster]:
        """Every cluster of the run, by representative then position, read from disk
        about ``batch_size`` edges at a time.  The clusters of a batch share their
        member lookups (see the module docstring): a small ``batch_size`` makes the
        first members come faster, a large one makes a full pass cheaper."""
        for edges in self._doc1_batches(batch_size):
            yield from _Batch(self, edges).clusters()

    def get_clusters(self, doc_name: str) -> List[Cluster]:
        """The clusters a document belongs to, as representative or member, by
        representative then position (every cluster of the run:
        :meth:`iter_clusters`).  They share one batch."""
        doc_id = self.index.doc_id(doc_name)
        representatives = np.unique(np.concatenate([[doc_id], self._as_doc2(doc_id)["doc1"].astype(np.int64)]))
        edges = np.concatenate([self._as_doc1(r) for r in representatives.tolist()])
        # Only the clusters holding the document; dropping the others leaves those apart.
        starts, ends = _cluster_bounds(edges)
        keep = [
            (a, b) for a, b in zip(starts.tolist(), ends.tolist())
            if int(edges["doc1"][a]) == doc_id or np.any(edges["doc2"][a:b] == doc_id)
        ]
        edges = np.concatenate([edges[a:b] for a, b in keep]) if keep else edges[:0]
        return _Batch(self, edges).clusters()

    def get_cluster(self, cluster_id: str) -> Cluster:
        """The cluster of id ``c<representative id>_<start>`` (:attr:`Cluster.id`,
        the ``cluster_id`` of the feature records).  Raises ``KeyError`` if the run
        has no such cluster."""
        match = CLUSTER_ID.fullmatch(str(cluster_id))
        if match is None:
            raise KeyError(cluster_id)
        doc1, start = int(match.group(1)), int(match.group(2))
        if doc1 >= self.index.num_documents:
            raise KeyError(cluster_id)
        for cluster in _Batch(self, self._as_doc1(doc1)).clusters():
            if cluster.start == start:
                return cluster
        raise KeyError(cluster_id)

    def write_clusters(self, path: str, include_exact_bounds: bool = False, include_texts: bool = False) -> int:
        """Write every cluster as a JSON line (:meth:`Cluster.to_dict`, the input of
        the feature extractor); returns their number.  Options: see
        :meth:`Cluster.get_members` (the texts are read once per batch)."""
        count = 0
        with open(path, "wb") as f:
            for cluster in self.iter_clusters():
                f.write(orjson.dumps(cluster.to_dict(include_exact_bounds, include_texts)) + b"\n")
                count += 1
        return count

    # -------------------------------------------------------------- statistics

    def describe(self) -> str:
        """A readable summary of the run, from one pass over the sorted edges
        (memory: a few bytes per document of the index and per cluster); the edge
        quantiles come from a systematic sample of at most ``DESCRIBE_SAMPLE`` edges."""
        n_edges, n_docs = len(self.edges), self.index.num_documents
        lines = [f"Clustering of {self.index_dir} ({n_docs:,} documents) in {self.out_dir}"]
        if not n_edges:
            return lines[0] + ": no edges."
        degree = np.zeros(n_docs, dtype=np.uint32)
        representatives, members, scores, spans, sizes = [], [], [], [], []
        largest: List[Tuple[int, int, int]] = []  # (size, representative id, start) of the largest clusters so far
        step, seen = -(-n_edges // DESCRIBE_SAMPLE), 0
        for batch in self._doc1_batches(1_000_000):
            reps, counts = np.unique(batch["doc1"], return_counts=True)  # whole stars: a batch ends with its last representative
            representatives.append(reps)
            members.append(counts)
            degree[reps] += counts.astype(np.uint32)
            ids, counts = np.unique(batch["doc2"], return_counts=True)
            degree[ids] += counts.astype(np.uint32)
            starts, ends = _cluster_bounds(batch)
            size = (ends - starts + 1).astype(np.int32)
            sizes.append(size)
            top = np.argsort(size)[::-1][:5]
            largest += [(int(size[i]), int(batch["doc1"][starts[i]]), int(batch["doc1_start"][starts[i]])) for i in top]
            largest = sorted(largest, reverse=True)[:5]
            sample = batch[(-seen) % step :: step]
            scores.append(sample["score"])
            spans.append(sample["doc1_end"].astype(np.int64) - sample["doc1_start"].astype(np.int64))
            seen += len(batch)
        involved = degree[degree > 0]
        representatives, members = np.concatenate(representatives), np.concatenate(members)
        scores, spans, sizes = np.concatenate(scores), np.concatenate(spans), np.concatenate(sizes)
        q = [0, 5, 25, 50, 75, 95, 100]
        lines += [
            f"{n_edges:,} edges among {len(involved):,} documents ({len(involved) / n_docs:.2%} of the index); "
            f"{len(representatives):,} representatives",
            f"edges per involved document: median {np.median(involved):.0f}, max {int(involved.max()):,}; "
            f"{np.count_nonzero(members >= 10):,} representatives with >= 10 edges, {np.count_nonzero(members >= 100):,} with >= 100",
            f"{len(sizes):,} clusters; documents per cluster, same quantiles: " + ", ".join(f"{v:.0f}" for v in np.percentile(sizes, q))
            + f"; {np.count_nonzero(sizes >= 10):,} clusters of >= 10 documents, {np.count_nonzero(sizes >= 100):,} of >= 100",
            "score quantiles (" + "/".join(map(str, q)) + "%): " + ", ".join(f"{v:.0f}" for v in np.percentile(scores, q)),
            "passage length in doc1 (recorded span, chars), same quantiles: " + ", ".join(f"{v:.0f}" for v in np.percentile(spans, q)),
        ]
        if step > 1:
            lines.append(f"(score and length quantiles from a systematic sample of {len(scores):,} edges)")
        top = np.argsort(members)[::-1][:5]
        names = self.index.doc_names(representatives[top])
        lines.append("largest stars: " + ", ".join(f"{name} ({int(members[i]):,} edges)" for name, i in zip(names, top)))
        names = self.index.doc_names([rep for _, rep, _ in largest])
        lines.append(
            "largest clusters: " + ", ".join(f"c{rep}_{start} of {name} ({size:,} documents)" for (size, rep, start), name in zip(largest, names))
        )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _spans(edges: np.ndarray, exact: Optional[np.ndarray], side: str) -> List[Tuple[int, int]]:
    """``(start, end)`` of the passage of each edge on ``side`` (``"doc1"`` or
    ``"doc2"``): the exact spans when ``exact`` is given, the recorded ones otherwise."""
    if exact is not None:
        return list(zip(exact[f"{side}_exact_start"].tolist(), exact[f"{side}_exact_end"].tolist()))
    return list(zip(edges[f"{side}_start"].tolist(), edges[f"{side}_end"].tolist()))


def _run(values: np.ndarray, value: int) -> slice:
    """The slice of the entries equal to ``value`` in the sorted ``values``.  They are
    copied first (a field of a memory map is strided, and ``np.searchsorted`` would
    copy it anyway): pass a small slice."""
    values = np.array(values)
    v = values.dtype.type(value)
    return slice(int(np.searchsorted(values, v, side="left")), int(np.searchsorted(values, v, side="right")))


def _cluster_bounds(edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The clusters of edges sorted by ``(doc1, doc1_start, doc2)``, as row slices
    ``[starts[i], ends[i])``: the runs of edges of one representative whose doc1
    spans overlap, transitively.  A cluster starts where ``doc1`` changes or where
    ``doc1_start`` reaches the largest ``doc1_end`` of the representative's edges
    before it (those of earlier clusters all end before it, so the largest end over
    the representative's edges is that of the current cluster); the running maximum
    is computed over ``doc1 << 32 | doc1_end``, which keeps it within one doc1."""
    n = len(edges)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    doc1 = edges["doc1"].astype(np.uint64)
    key = (doc1 << np.uint64(32)) | edges["doc1_end"].astype(np.uint64)
    running = np.maximum.accumulate(key)
    new = np.ones(n, dtype=bool)
    new[1:] = (doc1[1:] != doc1[:-1]) | (edges["doc1_start"][1:].astype(np.uint64) >= (running[:-1] & np.uint64(0xFFFFFFFF)))
    starts = np.flatnonzero(new)
    return starts, np.append(starts[1:], n)
