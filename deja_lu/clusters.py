"""Reading the results of a clustering run (see ``deja_lu.clustering``): its edges and
its clusters, with the index the run was made from.

::

    with ClusteringResults.read_from_dir("my_edges") as results:
        n_clusters = results.clusters_per_doc()            # by doc id: statistics of the run, as arrays
        edges = results.get_edges("some-document")        # its edges, as doc1 or doc2 (dicts)
        for cluster in results.get_clusters("some-document"):  # the passages it shares (Cluster objects)
            print(cluster, cluster.member_names)
            members = cluster.get_members(include_texts=True)  # Member objects, representative first
            urls = [m.url for m in cluster.get_members(include_url=True)]
        for cluster in results.iter_clusters(batch_size=1000):  # every cluster, streamed from disk
            ...
        cluster = results.get_cluster("c123_456")           # by id
        results.write_clusters("clusters.jsonl")             # one JSON line per cluster

        results.add_feats()                                  # once per run: extracts the features of its documents (a long job)
        feats, = results.get_doc_feats(["some-document"])   # its metadata and features: {"url": ..., ...}
        members = cluster.get_members(include_feats=True)    # idem for the members of a cluster, in Member.feats
        frame = results.doc_feats.to_frame(["url"])          # every clustered document, as a DataFrame

A **cluster** is a passage of a representative and the documents sharing it: the
edges of one ``doc1`` whose ``doc1`` spans overlap (transitively).  A
:class:`Cluster` holds its edges (internal ids) and its span in the representative;
its members (:class:`Member`: name, span, score and, on request, the exact span, the
texts, the features and the URL of the document) come from :meth:`Cluster.get_members`.
 
**Batches.**  The clusters streamed by :meth:`ClusteringResults.iter_clusters` (or
returned together by :meth:`ClusteringResults.get_clusters`) share a batch: what
their members need -- names, texts and URLs read back from the corpus, exact spans, features --
is computed for the whole batch the first time one of its clusters asks for it, in one
grouped read.  Iterating without looking at the members costs no lookup at all;
looking at the members of every cluster costs one read per batch, not one per
cluster.  For interactive use (only a few clusters inspected), pass a small
``batch_size``, e.g. 1000, so that the first texts come quickly.

**Features.**  :meth:`ClusteringResults.add_feats` computes the metadata and features of
the clustered documents (``deja_lu.feature_extractor``) and stores them with the run.
It goes through the documents, not through the clusters: a document is often in several
clusters, and is read and processed once, in the order of the corpus.  The clusters then
read the stored records (``include_feats=True``).

**Statistics.**  :meth:`ClusteringResults.cluster_table`, :meth:`~ClusteringResults.clusters_per_doc`
and :meth:`~ClusteringResults.reused_chars` return arrays computed from the edges of
the whole run, without reading any text.  What depends on the texts (e.g. the exact
length of the passages) is computed on a random sample of clusters
(:meth:`ClusteringResults.sample_clusters`), or on all of them in a much longer pass.
``experiments/clustering_stats.ipynb`` is an analysis of a run built on these.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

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
from .feature_extractor import DOCS_PER_PART, DocFeatures, doc_url, write_doc_feats
from .indexes import DOC_ID_DTYPE, TEXT_CHUNK, ForwardIndex

# The exact spans of an edge's passage, settled against the texts (utils.exact_bounds).
EXACT_DTYPE = np.dtype([(f"{side}_exact_{bound}", np.uint32) for side in ("doc1", "doc2") for bound in ("start", "end")])
EXACT_FIELDS = EXACT_DTYPE.names
TEXT_FIELDS = ("doc1_text", "doc2_text", "doc1_passage", "doc2_passage")
# A cluster in the table of a run (ClusteringResults.cluster_table).
CLUSTER_DTYPE = np.dtype(
    [
        ("representative", DOC_ID_DTYPE),
        ("start", np.uint32),
        ("end", np.uint32),
        ("n_edges", np.uint32),
        ("n_docs", np.uint32),  # distinct documents, representative included
        ("score", np.float32),
    ]
)
STATS_BATCH = 1_000_000  # edges read together by the statistics of a run
CLUSTER_ID = re.compile(r"c(\d+)_(\d+)")


# ---------------------------------------------------------------------------
# Clusters and their members
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Member:
    """A document of a cluster: its ``name``, the span ``[start, end)`` of the
    passage in it (recorded: from the first matched k-gram to the start of the last
    one), the ``score`` of its edge (the representative gets the largest of the
    cluster).  ``exact_start`` / ``exact_end`` (the exact span), ``text`` /
    ``passage``, ``feats`` (the record of the document, see
    ``feature_extractor.DocFeatures``) and ``url`` (None also for a document without
    one) are set when asked for (:meth:`Cluster.get_members`); the passage is cut at
    the exact span when it was asked for, at the recorded one otherwise."""

    name: str
    start: int
    end: int
    score: float
    is_representative: bool
    exact_start: Optional[int] = None
    exact_end: Optional[int] = None
    text: Optional[str] = None
    passage: Optional[str] = None
    feats: Optional[dict] = None
    url: Optional[str] = None

    def to_dict(self) -> dict:
        """The member as an entry of the ``docs`` of a cluster record (see
        :meth:`Cluster.to_dict`): ``id``, ``start``, ``end``, ``score``, then the
        fields that were asked for."""
        d = {"id": self.name, "start": self.start, "end": self.end, "score": self.score}
        if self.exact_start is not None:
            d["exact_start"], d["exact_end"] = self.exact_start, self.exact_end
        if self.text is not None:
            d["text"], d["passage"] = self.text, self.passage
        if self.feats is not None:
            d["feats"] = self.feats
        if self.url is not None:
            d["url"] = self.url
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

    def get_members(
        self, include_exact_bounds: bool = False, include_texts: bool = False, include_feats: bool = False, include_url: bool = False
    ) -> List[Member]:
        """The documents of the cluster, representative first, then the others by
        ``(start in the representative, id)``.  ``include_exact_bounds`` settles the
        exact span of the passage in every document (``utils.exact_bounds``: token by
        token in lock-step in the two texts, up to the first difference; the
        representative's covers those of all its edges); ``include_texts`` adds the
        texts and the passages.  Both read the documents back from the corpus, for the
        whole batch of the cluster at once (see the module docstring).
        ``include_feats`` adds the features of the documents, read likewise from the
        directory of the run, where they must have been extracted
        (:meth:`ClusteringResults.add_feats`).  ``include_url`` adds the URLs of the
        documents, which need no extraction: they are read from the corpus, unless the
        texts or the features have been."""
        edges, batch = self.edges, self._batch
        names = batch.member_names()[self._a : self._b]
        exact = batch.exact()[self._a : self._b] if include_exact_bounds else None
        texts = batch.texts() if include_texts else None
        feats = batch.feats() if include_feats else None
        urls = batch.urls() if include_url else None  # last: found in what the others have read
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
            members.append(
                Member(
                    name, s, e, score, k == 0, xs, xe, text, passage,
                    feats=feats[doc_id] if feats is not None else None, url=urls[doc_id] if urls is not None else None,
                )
            )
        return members

    def to_dict(
        self, include_exact_bounds: bool = False, include_texts: bool = False, include_feats: bool = False, include_url: bool = False
    ) -> dict:
        """The cluster as a JSON-able record ``{"id", "representative", "start",
        "end", "docs": [...]}``, ``docs`` being its members (:meth:`Member.to_dict`,
        options as in :meth:`get_members`; with ``include_url``, the ``url`` of a
        document without one is None)."""
        members = self.get_members(include_exact_bounds, include_texts, include_feats, include_url)
        docs = [m.to_dict() for m in members]
        if include_url:
            for doc, m in zip(docs, members):
                doc["url"] = m.url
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
        self._feats: Optional[Dict[int, dict]] = None
        self._urls: Optional[Dict[int, Optional[str]]] = None

    def clusters(self) -> List[Cluster]:
        return [Cluster(self, i) for i in range(len(self.starts))]

    def doc_ids(self) -> np.ndarray:
        """The internal ids, increasing, of the documents of the batch."""
        return np.unique(np.concatenate([self.edges["doc1"], self.edges["doc2"]]))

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
            self._texts, self._urls = self.results._texts_and_urls(self.doc_ids())
        return self._texts

    def exact(self) -> np.ndarray:
        if self._exact is None:
            self._exact = self.results._settle(self.edges, self.texts())
        return self._exact

    def feats(self) -> Dict[int, dict]:
        if self._feats is None:
            ids = self.doc_ids().tolist()
            self._feats = dict(zip(ids, self.results.doc_feats.get(ids)))
        return self._feats

    def urls(self) -> Dict[int, Optional[str]]:
        """The URLs of the documents: those of their features if these have been read,
        else from the corpus (:meth:`texts` sets them too)."""
        if self._urls is None:
            if self._feats is not None:
                self._urls = {d: feats["url"] for d, feats in self._feats.items()}
            else:
                self._urls = self.results._urls(self.doc_ids())
        return self._urls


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
        self._doc_feats: Optional[DocFeatures] = None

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
        self._sorted = self._doc_feats = None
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
        texts, _ = self._texts_and_urls(np.concatenate([edges["doc1"], edges["doc2"]]))
        exact = self._settle(edges, texts) if include_exact_bounds else None
        return exact, texts if include_texts else None

    def _texts_and_urls(self, doc_ids: np.ndarray) -> Tuple[Dict[int, str], Dict[int, Optional[str]]]:
        """The texts and the URLs of documents, read back from the corpus in one grouped
        read."""
        ids = np.unique(np.asarray(doc_ids, dtype=np.int64)).tolist()
        docs = self.index.retrieve_docs_by_id(ids)
        return {d: doc["text"] for d, doc in zip(ids, docs)}, {d: doc_url(doc) for d, doc in zip(ids, docs)}

    def _urls(self, doc_ids: np.ndarray) -> Dict[int, Optional[str]]:
        """The URLs of documents, read back from the corpus in its order, ``TEXT_CHUNK``
        documents at a time, so that their texts are not held in memory together."""
        ids = np.unique(np.asarray(doc_ids, dtype=np.int64))
        locations = self.index.doc_locations(ids)
        ids = ids[np.lexsort((locations["offset"], locations["file"]))]
        urls: Dict[int, Optional[str]] = {}
        for start in range(0, len(ids), TEXT_CHUNK):
            chunk = ids[start : start + TEXT_CHUNK]
            urls.update(zip(chunk.tolist(), map(doc_url, self.index.retrieve_docs_by_id(chunk))))
        return urls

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

    # ---------------------------------------------------------------- features

    def add_feats(
        self,
        lang_code: Optional[str] = None,
        pub_date: bool = True,
        n_workers: Optional[int] = None,
        job: int = 0,
        n_jobs: int = 1,
        delete_existing: bool = False,
        docs_per_part: int = DOCS_PER_PART,
    ) -> None:
        """Extract the metadata and features of every document that is in at least one
        cluster, and store them in the directory of the run (``doc_feats/``, see
        ``deja_lu.feature_extractor``), where :attr:`doc_feats`, :meth:`get_doc_feats`
        and ``get_members(include_feats=True)`` read them.  To be done once per run;
        a stopped extraction is resumed by the same call.

        The features come from the fields of the corpus listed in
        ``feature_extractor.CORPUS_FIELDS``.  Those that the corpus does not have are
        reported in a warning, and their features are None.  ``lang_code`` (an OpenLID
        code, e.g. ``nob_Latn``) is the language that the language features are relative
        to: by default, the most common one in a random sample of the documents.
        ``pub_date=False`` leaves out the publication dates (``htmldate``).

        This call is job ``job`` of ``n_jobs`` identical ones, which share the
        documents, with ``n_workers`` processes (default: the CPUs available).
        Features made with other settings or from other edges are refused, unless
        ``delete_existing`` removes them first (single job only)."""
        self._doc_feats = None
        write_doc_feats(
            self.out_dir, self.index, self.params.range_size, lang_code=lang_code, pub_date=pub_date, n_workers=n_workers,
            job=job, n_jobs=n_jobs, delete_existing=delete_existing, docs_per_part=docs_per_part,
        )

    @property
    def doc_feats(self) -> DocFeatures:
        """The metadata and features of the documents that are in at least one cluster,
        by internal id (``feature_extractor.DocFeatures``), opened on first use.  They
        are extracted by :meth:`add_feats`: ``FileNotFoundError`` if that was not done
        for this run, ``ValueError`` if it is not complete or was done on other edges."""
        if self._doc_feats is None:
            self._doc_feats = DocFeatures(self.out_dir)
        return self._doc_feats

    def get_doc_feats(self, doc_names: Sequence[str]) -> List[dict]:
        """The metadata and features of several documents (see :attr:`doc_feats`), in
        the order given.  ``KeyError`` for a document that is in no cluster."""
        return self.doc_feats.get([self.index.doc_id(name) for name in doc_names])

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
        """The cluster of id ``c<representative id>_<start>`` (:attr:`Cluster.id`).
        Raises ``KeyError`` if the run has no such cluster."""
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

    def write_clusters(
        self,
        path: str,
        include_exact_bounds: bool = False,
        include_texts: bool = False,
        include_feats: bool = False,
        include_url: bool = False,
    ) -> int:
        """Write every cluster as a JSON line (:meth:`Cluster.to_dict`); returns their
        number.  Options: see :meth:`Cluster.get_members` (the texts, the features and
        the URLs are read once per batch)."""
        count = 0
        with open(path, "wb") as f:
            for cluster in self.iter_clusters():
                f.write(orjson.dumps(cluster.to_dict(include_exact_bounds, include_texts, include_feats, include_url)) + b"\n")
                count += 1
        return count

    # -------------------------------------------------------------- statistics

    def cluster_table(self) -> np.ndarray:
        """One :data:`CLUSTER_DTYPE` record per cluster, in the order of
        :meth:`iter_clusters`: ``representative`` (internal id), ``start`` / ``end``
        (the span in the representative), ``n_edges``, ``n_docs`` (the *distinct*
        documents, representative included: a document in which the passage occurs
        several times has several edges in the cluster) and ``score`` (the largest of
        the edges).  One pass over the sorted edges; no text is read."""
        tables = []
        for edges in self._doc1_batches(STATS_BATCH):
            starts, ends = _cluster_bounds(edges)
            cluster, _ = _cluster_members(edges, starts, ends)
            table = np.empty(len(starts), dtype=CLUSTER_DTYPE)
            table["representative"], table["start"] = edges["doc1"][starts], edges["doc1_start"][starts]
            table["end"] = np.maximum.reduceat(edges["doc1_end"], starts)
            table["n_edges"] = ends - starts
            table["n_docs"] = np.bincount(cluster, minlength=len(starts)) + 1
            table["score"] = np.maximum.reduceat(edges["score"], starts)
            tables.append(table)
        return np.concatenate(tables) if tables else np.empty(0, dtype=CLUSTER_DTYPE)

    def clusters_per_doc(self) -> np.ndarray:
        """The number of clusters every document of the index belongs to, as
        representative or member (0 for a document that shares nothing), by internal
        id.  One pass over the sorted edges; no text is read."""
        counts = np.zeros(self.index.num_documents, dtype=np.int64)
        for edges in self._doc1_batches(STATS_BATCH):
            starts, ends = _cluster_bounds(edges)
            _, members = _cluster_members(edges, starts, ends)
            for ids in (edges["doc1"][starts], members):
                ids, n = np.unique(ids, return_counts=True)
                counts[ids] += n
        return counts

    def reused_chars(self) -> np.ndarray:
        """The number of characters of every document of the index that lie in a
        passage shared with another document, by internal id: the union of the
        recorded spans of its edges, as doc1 or doc2 (a recorded span stops at the
        start of the last matched k-gram, a little short of the end of the passage).
        Every copy of a passage counts, that of its representative included.  No text
        is read; for the lengths of the documents, see ``ForwardIndex.text_lengths``."""
        self._ensure_sorted()
        n_docs, size = self.index.num_documents, self.params.range_size
        covered = np.zeros(n_docs, dtype=np.int64)
        for r, lo in enumerate(range(0, n_docs, size)):
            hi = min(lo + size, n_docs)
            first, last = (min(b, len(self._bounds) - 1) for b in (lo // self._block_size, -(-hi // self._block_size)))
            as_doc1 = self._sorted[self._bounds[first] : self._bounds[last]]
            as_doc1 = as_doc1[(as_doc1["doc1"] >= lo) & (as_doc1["doc1"] < hi)]  # the blocks overlap the neighbouring ranges
            as_doc2 = self._files.view(*self._chunks[r]) if r in self._chunks else as_doc1[:0]
            docs, starts, ends = (
                np.concatenate([as_doc1[f"doc1{field}"], as_doc2[f"doc2{field}"]]).astype(np.int64) for field in ("", "_start", "_end")
            )
            covered[lo:hi] = _covered_chars(docs - lo, starts, ends, hi - lo)
        return covered

    def sample_clusters(self, n: int, seed: int = 0) -> List[Cluster]:
        """``n`` clusters of the run drawn at random (all of them if it has fewer), in
        the order of :meth:`iter_clusters`; the same for the same ``seed``.  They share
        one batch: the texts of all their members are read together, and held in
        memory, the first time one of them asks for it (see the module docstring).
        For statistics on the texts; the first clusters of :meth:`iter_clusters` are
        no random sample (a small id is the representative of more documents)."""
        if n < 1:
            raise ValueError("n must be at least 1")
        n_edges = self.cluster_table()["n_edges"].astype(np.int64)
        ends = np.cumsum(n_edges)  # the clusters partition the sorted edges, in order
        chosen = np.sort(np.random.default_rng(seed).choice(len(ends), size=min(n, len(ends)), replace=False)) if len(ends) else []
        rows = [np.arange(ends[i] - n_edges[i], ends[i]) for i in chosen]
        # Dropping the other clusters leaves these apart (see get_clusters).
        edges = np.array(self.edges[np.concatenate(rows)]) if rows else np.empty(0, dtype=EDGE_DTYPE)
        return _Batch(self, edges).clusters()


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


def _cluster_members(edges: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The distinct ``(cluster, doc2)`` pairs of the clusters ``[starts[i], ends[i])``
    of ``edges`` (:func:`_cluster_bounds`), as two aligned arrays sorted by cluster
    (its index ``i``) then id: a document has several edges in a cluster when the
    passage occurs several times in it."""
    cluster = np.repeat(np.arange(len(starts)), ends - starts)
    doc2 = edges["doc2"].astype(np.int64)
    order = np.lexsort((doc2, cluster))
    cluster, doc2 = cluster[order], doc2[order]
    new = np.ones(len(edges), dtype=bool)
    new[1:] = (cluster[1:] != cluster[:-1]) | (doc2[1:] != doc2[:-1])
    return cluster[new], doc2[new]


def _covered_chars(docs: np.ndarray, starts: np.ndarray, ends: np.ndarray, n_docs: int) -> np.ndarray:
    """The number of characters of every document ``0 .. n_docs - 1`` covered by at
    least one of the spans ``[starts[k], ends[k])`` of ``docs[k]`` (int64 arrays, in
    any order).  Spans are taken by start: each adds what lies beyond the largest end
    of those before it in its document (a running maximum over ``doc << 32 | end``,
    as in :func:`_cluster_bounds`)."""
    order = np.lexsort((starts, docs))
    docs, starts, ends = docs[order], starts[order], ends[order]
    running = np.maximum.accumulate((docs << 32) | ends)
    covered_to = np.zeros(len(docs), dtype=np.int64)
    covered_to[1:] = np.where(docs[1:] == docs[:-1], running[:-1] & 0xFFFFFFFF, 0)
    added = np.maximum(ends - np.maximum(starts, covered_to), 0)
    return np.bincount(docs, weights=added, minlength=n_docs).astype(np.int64)
