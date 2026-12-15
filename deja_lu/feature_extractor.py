"""Features and metadata of the documents of a clustering run, e.g. for guessing the
original *source* of a passage they share.

For every document that belongs to at least one cluster of a run (see
``deja_lu.clustering``), one record is made from its JSON line in the corpus: its
metadata (URL, host, crawl time, WARC file...) and features of its text and URL
(length, quality estimates, minhash duplicate count, language scores, publication
date...); :meth:`FeatureExtractor.extract_text_feats` lists them.  The records are
stored once per document, whatever the number of its clusters, in the directory of the
run::

    with ClusteringResults.read_from_dir("my_edges") as results:
        results.add_feats()                                         # writes my_edges/doc_feats/
        feats, = results.get_doc_feats(["some-document"])           # {"id": ..., "url": ..., ...}
        frame = results.doc_feats.to_frame(["url", "crawl_ts"])     # every clustered document, by doc id
        for cluster in results.iter_clusters():
            urls = [m.feats["url"] for m in cluster.get_members(include_feats=True)]

What is expected of the corpus
------------------------------
:data:`CORPUS_FIELDS` lists the fields of the JSON lines that are read (those of the
HPLT corpora), and the features each of them gives.  None is required: without a field,
the features that need it are None, in records that keep the same keys.  The fields that
no document has, in a random sample of :data:`SAMPLE_SIZE` clustered documents, are
reported in a warning before the extraction (:func:`check_corpus_fields`).  The same
sample gives the language of the corpus, the most common one of its documents
(:func:`most_common_lang`), which some features are relative to.

How the work is distributed
---------------------------
The index of the run knows where the line of every document is in the corpus files
(``ForwardIndex.doc_locations``), so only the clustered documents are read, in one
phase:

1. Every job lists the clustered documents from the edges (:func:`clustered_docs`, a
   few seconds), sorts them by position in the corpus and cuts them into **parts** of
   ``docs_per_part`` documents.  The jobs thus agree on the parts without talking to
   each other.  A part is a stretch of the corpus of its own: it is read
   sequentially, and two parts hardly ever decompress the same block.
2. Job ``j`` of ``n_jobs`` (e.g. a SLURM job array) takes the parts ``j, j + n_jobs,
   ...``, ``n_workers`` at a time.

A part whose output exists is skipped, so a stopped run is resumed by running the same
command again.  The parts do not depend on ``n_jobs``, which may change in between.
There is nothing to run once the jobs are done.

Files
-----
In the ``doc_feats`` subdirectory of the run:

- ``params.json``: the settings of the extraction, the number of documents and parts,
  and the ranges of edges the documents were listed from (features that no longer match
  the edges of the run are refused);
- ``part-NNNNN.jsonl.zst``: the records of a part, one JSON line per document, in the
  order of the corpus (in the seekable layout of ``deja_lu.seekable``, which any zstd
  tool reads);
- ``part-NNNNN.npy``: the :data:`LOOKUP_DTYPE` array locating the record of each of its
  documents.  Written last: it marks the part as done.

Components: :class:`FeatureExtractor` (the feature computations), :func:`write_doc_feats`
(the extraction for a run, behind ``ClusteringResults.add_feats``),
:class:`DocFeatures` (the reader), and :class:`WebGraph`, the host graph of Common Crawl
(CC) reduced to a set of hosts, built once with :meth:`WebGraph.build` from the release
fetched by :func:`cc_download_script`.  The web graph is not part of the records: it
gives the authority of a host and the links between hosts from the ``host`` of the
records (:meth:`FeatureExtractor.extract_graph_feats`).
"""

from __future__ import annotations

import gzip
import io
import json
import multiprocessing as mp
import os
import re
import shutil
import socket
import sys
import time
from collections import Counter
from html import escape
from typing import Any, Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Set, Tuple
from urllib.parse import SplitResult, urlsplit

import numpy as np
import orjson

from . import index_builder, indexes, seekable, utils
from .clustering import DOC_FEATS_DIR, _chunks, completed_ranges, iter_edges
from .indexes import DOC_ID_DTYPE, LOCATION_DTYPE, NO_FILE, ForwardIndex

CC_RELEASE = "cc-main-2025-oct-nov-dec"
CC_BASE_URL = "https://data.commoncrawl.org/projects/hyperlinkgraph"
WEBGRAPH_FILE = "webgraph.npz"
CORPUS_SUFFIXES = (".jsonl.zst", ".jsonl.gz", ".jsonl")

FEATS_PARAMS_FILE = "params.json"
FEATS_FORMAT = 1  # layout of doc_feats/; bumped when it or the fields of the records change
DOCS_PER_PART = 10_000
SAMPLE_SIZE = 1000  # documents looked at before an extraction: language and fields of the corpus
# Where the record of a document is in the decompressed .jsonl.zst file of its part.
LOOKUP_DTYPE = np.dtype([("doc", DOC_ID_DTYPE), ("offset", np.uint64), ("length", np.uint32)])


class CorpusField(NamedTuple):
    """A field expected in the JSON lines of a corpus: the ``types`` its value may have,
    the ``feats`` that cannot be computed without it, and the ``other_names`` under
    which it is looked up when it is missing or empty."""

    types: Tuple[type, ...]
    feats: Tuple[str, ...]
    other_names: Tuple[str, ...] = ()


# The fields that FeatureExtractor.extract_text_feats reads, by name (HPLT corpora), and
# what each is for.  Every feature of a record is listed once.
CORPUS_FIELDS: Dict[str, CorpusField] = {
    # The index requires the text.  The publication date is helped by "u" and "ts", and by "xml" if there is one.
    "text": CorpusField((str,), ("n_chars", "n_words", "n_segments", "pub_date")),
    # URL of the page
    "u": CorpusField((str,), ("url", "host", "domain", "tld", "url_depth", "is_https", "url_has_query", "url_date"), ("url",)),
    # Quality: Web Docs Scorer (list, the document score first), educational value, {model: score}, {register: probability}, {annotation: value}
    "doc_scores": CorpusField((list,), ("wds_score",)),
    "bsc-edu": CorpusField((int, float), ("bsc_edu",)),
    "finepdfs-edu": CorpusField((int, float), ("finepdfs_edu",)),
    "jql": CorpusField((dict,), ("jql_mean",)),
    "web-register": CorpusField((dict,), ("register_top", "register_mt")),
    "propella-4b": CorpusField((dict,), ("propella",)),
    # Size of the minhash cluster of near-duplicates
    "cluster_size": CorpusField((int,), ("minhash_cluster_size",)),
    # Language: {"lang": [code, ...], "prob": [...]} by decreasing probability, [code of each segment], declared in the HTML
    "openlid_v3": CorpusField((dict,), ("lang_top", "lang_prob"), ("openlid_v2",)),
    "seg_langs_openlid_v3": CorpusField((list,), ("seg_lang_ratio",), ("seg_langs",)),
    "htmllang": CorpusField((list, str), ("html_lang",)),
    # Crawl: timestamp, name, WARC file and offset in it, MIME type, robots.txt, filter decision, [span of each personal datum]
    "ts": CorpusField((str,), ("crawl_ts",)),
    "crawl_id": CorpusField((str,), ("crawl_id",)),
    "f": CorpusField((str,), ("crawl_source", "warc_file")),
    "o": CorpusField((int,), ("warc_offset",)),
    "c": CorpusField((str,), ("mime_type",)),
    "allowed": CorpusField((bool,), ("robots_allowed",)),
    "filter": CorpusField((str,), ("filter",)),
    "pii": CorpusField((list,), ("n_pii",)),
}


_SHARED: Dict[str, Any] = {}  # large read-only inputs of pool workers, inherited through fork


# ------------------------------------------------------------------------ processes


def n_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _fork_pool(n_workers: int):
    """A pool of forked workers, which see the module globals (``_SHARED``) of the
    parent as they were when the pool was created."""
    return mp.get_context("fork").Pool(max(1, n_workers))


def _tmp_name(path: str) -> str:
    """A temporary name next to ``path``, of this process only (across nodes too)."""
    return f"{path}.tmp-{socket.gethostname()}-{os.getpid()}"


def write_atomic(path: str, data: bytes) -> None:
    """Write ``data`` to ``path`` through a temporary file and a rename, so that a
    reader never sees a partial file and concurrent writers of the same content are
    harmless."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = _tmp_name(path)
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


# ----------------------------------------------------------------- hosts and dates


def _split_url(url: Optional[str]) -> Optional[SplitResult]:
    """The parts of ``url``, or None without one or for a malformed one."""
    try:
        return urlsplit(url) if url else None
    except ValueError:
        return None


def hostname(url: Optional[str]) -> Optional[str]:
    """The lower-case host of ``url`` without trailing dot, or None."""
    parts = _split_url(url)
    host = parts.hostname if parts else None
    return host.rstrip(".") or None if host else None


def reverse_host(host: str) -> str:
    """``www.yr.no`` -> ``no.yr.www``, the form used by the CC web graph."""
    return ".".join(reversed(host.split(".")))


_tldextract: Any = None
_COMMON_SLDS = {"co", "com", "org", "net", "gov", "edu", "ac", "or", "ne", "go", "mil"}


def registered_domain(host: str) -> str:
    """``www.bbc.co.uk`` -> ``bbc.co.uk``, with the public suffix list bundled in
    ``tldextract`` when installed (no network access), else a two-label heuristic
    knowing a few common second-level domains."""
    global _tldextract
    if _tldextract is None:
        try:
            import tldextract

            _tldextract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
        except ImportError:
            _tldextract = False
    if _tldextract:
        ext = _tldextract(host)
        return getattr(ext, "top_domain_under_public_suffix", None) or ext.registered_domain or host
    labels = host.split(".")
    if labels[-1].isdigit():  # an IP address
        return host
    if len(labels) > 2 and len(labels[-1]) == 2 and labels[-2] in _COMMON_SLDS:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


_URL_DATE_RE = re.compile(r"(?:^|[/_-])((?:19|20)\d\d)[/-](0[1-9]|1[0-2])(?:[/-](0[1-9]|[12]\d|3[01]))?(?=[/_.-]|$)")


def url_date(url: Optional[str]) -> Optional[str]:
    """A ``YYYY-MM[-DD]`` date in the path of ``url`` (``/2015/06/18/title``), or None."""
    parts = _split_url(url)
    m = _URL_DATE_RE.search(parts.path) if parts else None
    if m is None:
        return None
    year, month, day = m.groups()
    return f"{year}-{month}" if day is None else f"{year}-{month}-{day}"


_find_date: Any = None


def find_pub_date(text: str, html: Optional[str], url: Optional[str], max_date: Optional[str]) -> Optional[str]:
    """The publication date (``YYYY-MM-DD``) estimated by ``htmldate`` from the
    ``html`` markup when given, else from the plain ``text`` (wrapped in
    paragraphs), helped by the URL and bounded by ``max_date`` (the crawl
    timestamp).  None when nothing is found or ``htmldate`` is not installed."""
    global _find_date
    if _find_date is None:
        try:
            from htmldate import find_date

            _find_date = find_date
        except ImportError:
            _find_date = False
            print("Warning: htmldate is not installed, publication dates are not extracted", file=sys.stderr)
    if not _find_date or not (html or text):
        return None
    markup = html or "<html><body>" + "".join(f"<p>{escape(p)}</p>" for p in text.split("\n") if p.strip()) + "</body></html>"
    try:
        return _find_date(markup, url=url, extensive_search=True, original_date=True, max_date=max_date[:10] if max_date else None)
    except Exception:  # htmldate chokes on some markup; no date is the right answer then
        return None


_HOST_RE = re.compile(rb'"u"\s*:\s*"[A-Za-z][A-Za-z0-9+.-]*://([^/"?#\\:]+)')


def _host_in(line: bytes) -> Optional[str]:
    m = _HOST_RE.search(line)
    return m.group(1).decode("utf-8", "replace").lower().rstrip(".") if m else None


def _file_hosts(path: str) -> Set[str]:
    return {host for line in utils.stream_lines(path) if (host := _host_in(line))}


def collect_corpus_hosts(corpus_files: Sequence[str], n_workers: Optional[int] = None) -> Set[str]:
    """All the URL hosts of the documents of the corpus files (one parallel pass)."""
    hosts: Set[str] = set()
    with _fork_pool(min(n_workers or n_cpus(), len(corpus_files))) as pool:
        for part in pool.imap_unordered(_file_hosts, corpus_files):
            hosts |= part
    return hosts


# ------------------------------------------------------------------------ web graph

# Columns of WebGraph.stats: harmonic centrality and PageRank (rank position and value)
# of the host, its in/out-degree in the whole graph, and the same ranks (plus number
# of hosts) of its registered domain.  NaN = unknown.
HOST_STATS = (
    "hc_pos", "hc_val", "pr_pos", "pr_val", "in_degree", "out_degree",
    "domain_hc_pos", "domain_hc_val", "domain_pr_pos", "domain_pr_val", "domain_n_hosts",
)
_INT_STATS = {s for s in HOST_STATS if s.endswith(("_pos", "degree", "n_hosts"))}


def cc_files(cc_dir: str) -> Dict[str, Any]:
    """The files of a CC web graph release under ``cc_dir`` (layout of
    :func:`cc_download_script`): ``vertices`` and ``edges`` (lists of
    ``host/vertices/*.txt.gz``, ``host/edges/*.txt.gz``), ``host_ranks`` and
    ``domain_ranks`` (None when the domain ranks were not downloaded)."""

    def listing(sub: str, suffix: str) -> list:
        d = os.path.join(cc_dir, sub)
        return utils.get_filtered_files(d, file_suffixes=(suffix,)) if os.path.isdir(d) else []

    files = {
        "vertices": listing("host/vertices", ".txt.gz"),
        "edges": listing("host/edges", ".txt.gz"),
        "host_ranks": listing("host", "host-ranks.txt.gz"),
        "domain_ranks": listing("domain", "domain-ranks.txt.gz"),
    }
    for key in ("vertices", "edges", "host_ranks"):
        if not files[key]:
            raise FileNotFoundError(f"No {key} file of a CC web graph under {cc_dir}: see cc_download_script()")
    files["host_ranks"] = files["host_ranks"][0]
    files["domain_ranks"] = files["domain_ranks"][0] if files["domain_ranks"] else None
    return files


def cc_download_script(cc_dir: str, release: str = CC_RELEASE) -> str:
    """A bash script downloading the host-level vertices, edges and ranks and the
    domain-level ranks of a CC web graph ``release`` into ``cc_dir`` (about 50 GiB
    for the late-2025 releases), in the layout expected by :func:`cc_files`."""
    base = f"{CC_BASE_URL}/{release}"
    return f"""#!/bin/bash
set -euo pipefail
mkdir -p "{cc_dir}/host" "{cc_dir}/domain" && cd "{cc_dir}"
for kind in vertices edges; do
    curl -sL "{base}/host/{release}-host-$kind.paths.gz" | gunzip > host/$kind.paths
    sed 's#^#https://data.commoncrawl.org/#' host/$kind.paths | wget -q --show-progress -nc -x -nH --cut-dirs=3 -i -
done
wget -q --show-progress -nc -P host "{base}/host/{release}-host-ranks.txt.gz"
wget -q --show-progress -nc -P domain "{base}/domain/{release}-domain-ranks.txt.gz"
"""


def _sorted_bytes(names: Iterable[str]) -> np.ndarray:
    """Unique UTF-8 encodings of ``names`` as a sorted fixed-width bytes array."""
    keys = sorted({n.encode("utf-8") for n in names})
    return np.array(keys, dtype="S") if keys else np.empty(0, "S1")


def _find(sorted_values: np.ndarray, queries: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``(positions, found)`` of ``queries`` in a sorted array."""
    m = len(sorted_values)
    if m == 0:
        return np.zeros(len(queries), np.int64), np.zeros(len(queries), bool)
    pos = np.searchsorted(sorted_values, queries)
    return pos, (pos < m) & (sorted_values[np.minimum(pos, m - 1)] == queries)


def _read_ranks(path: str, rev_index: Dict[bytes, int]) -> np.ndarray:
    """``(len(rev_index), 5)``: harmonic centrality position and value, PageRank
    position and value, and number of hosts (domain files only) of the reversed
    names of ``rev_index`` found in a CC ranks file; NaN when absent."""
    out = np.full((len(rev_index), 5), np.nan)
    with gzip.open(path, "rb") as f:
        for line in f:
            if line.startswith(b"#"):
                continue
            parts = line.rstrip(b"\n").split(b"\t")
            i = rev_index.get(parts[4])
            if i is not None:
                out[i, :4] = [float(x) for x in parts[:4]]
                if len(parts) > 5:
                    out[i, 4] = float(parts[5])
    return out


def _find_vertices(path: str) -> List[Tuple[int, int]]:
    """``(host index, CC vertex id)`` of the hosts of ``_SHARED["rev_index"]`` in one vertices file."""
    rev_index, hits = _SHARED["rev_index"], []
    with gzip.open(path, "rb") as f:
        for line in f:
            vid, _, rev = line.rstrip(b"\n").partition(b"\t")
            if (i := rev_index.get(rev)) is not None:
                hits.append((i, int(vid)))
    return hits


def _read_pairs(path: str, block_size: int = 32 << 20) -> Iterator[np.ndarray]:
    """The integer pairs of a gzipped two-column text file, as ``(k, 2)`` arrays per block."""
    rest = b""
    with gzip.open(path, "rb") as f:
        while block := f.read(block_size):
            block = rest + block
            cut = block.rfind(b"\n") + 1
            block, rest = block[:cut], block[cut:]
            if block:
                yield np.fromstring(block, dtype=np.int64, sep=" ").reshape(-1, 2)
    if rest.strip():
        yield np.fromstring(rest, dtype=np.int64, sep=" ").reshape(-1, 2)


def _scan_edges(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Over the sorted CC ids ``_SHARED["ids"]``, for one edges file: ``(in_degree,
    out_degree, pairs)`` -- the degrees count every arc touching an id, ``pairs`` are
    the arcs between two of them (positions in the id array)."""
    ids = _SHARED["ids"]
    m = len(ids)
    in_deg, out_deg, pairs = np.zeros(m, np.int64), np.zeros(m, np.int64), [np.empty((0, 2), np.int64)]
    for arcs in _read_pairs(path):
        src, src_ok = _find(ids, arcs[:, 0])
        dst, dst_ok = _find(ids, arcs[:, 1])
        out_deg += np.bincount(src[src_ok], minlength=m)
        in_deg += np.bincount(dst[dst_ok], minlength=m)
        both = src_ok & dst_ok
        pairs.append(np.stack([src[both], dst[both]], axis=1))
    return in_deg, out_deg, np.concatenate(pairs)


class WebGraph:
    """The CC host-level web graph reduced to a set of hosts: ``hosts`` (sorted
    bytes), ``stats`` (one row per host, columns :data:`HOST_STATS`) and ``edges``
    (the arcs among the hosts, as sorted keys ``src * n + dst``)."""

    def __init__(self, hosts: np.ndarray, stats: np.ndarray, edges: np.ndarray, meta: Optional[dict] = None):
        self.hosts, self.stats, self.edges, self.meta = hosts, stats, edges, meta or {}

    def __len__(self) -> int:
        return len(self.hosts)

    def index(self, host: Optional[str]) -> int:
        """Position of ``host`` in ``hosts``, -1 if absent."""
        if not host or len(host.encode("utf-8")) > self.hosts.dtype.itemsize:
            return -1
        pos, found = _find(self.hosts, np.array([host.encode("utf-8")], dtype=self.hosts.dtype))
        return int(pos[0]) if found[0] else -1

    def host_feats(self, host: Optional[str]) -> Optional[dict]:
        """The :data:`HOST_STATS` of ``host`` (None for unknown values), with ``found``
        (the host is a CC vertex; else only the domain-level stats may be known) and
        ``domain``; None for a host outside the graph's host set."""
        i = self.index(host)
        if i < 0:
            return None
        feats = {
            name: None if np.isnan(v) else int(v) if name in _INT_STATS else float(v)
            for name, v in zip(HOST_STATS, self.stats[i])
        }
        return {"found": feats["hc_pos"] is not None, "domain": registered_domain(host), **feats}

    def has_link(self, src: str, dst: str) -> bool:
        i, j = self.index(src), self.index(dst)
        return i >= 0 and j >= 0 and bool(_find(self.edges, np.array([i * len(self) + j]))[1][0])

    def links_among(self, hosts: Iterable[str]) -> List[Tuple[str, str]]:
        """Every directed pair ``(a, b)`` of distinct given hosts with an arc a -> b."""
        known = sorted({h for h in hosts if h and self.index(h) >= 0})
        return [(a, b) for a in known for b in known if a != b and self.has_link(a, b)]

    def save(self, path: str) -> None:
        np.savez(path + ".tmp.npz", hosts=self.hosts, stats=self.stats, edges=self.edges, meta=json.dumps(self.meta))
        os.replace(path + ".tmp.npz", path)

    @classmethod
    def load(cls, path: str) -> "WebGraph":
        with np.load(path) as d:
            return cls(d["hosts"], d["stats"], d["edges"], json.loads(str(d["meta"])))

    @classmethod
    def build(cls, cc_dir: str, hosts: Iterable[str], out_path: Optional[str] = None, n_workers: Optional[int] = None) -> "WebGraph":
        """Reduce the CC release downloaded under ``cc_dir`` to ``hosts``, in one pass
        over each of its files: vertices (ids of the hosts; parallel), host ranks,
        edges (degrees and arcs among the hosts; parallel) and domain ranks.  Saved
        to ``out_path`` (``.npz``) when given."""
        t0, n_workers = time.time(), n_workers or n_cpus()
        files = cc_files(cc_dir)
        host_arr = _sorted_bytes(h.lower().rstrip(".") for h in hosts if h)
        names = [h.decode("utf-8") for h in host_arr.tolist()]
        n = len(names)
        stats = np.full((n, len(HOST_STATS)), np.nan)
        print(f"Reducing the web graph of {cc_dir} to {n:,} hosts with {n_workers} workers", flush=True)

        # 1. vertex ids of the hosts
        _SHARED["rev_index"] = {reverse_host(h).encode("utf-8"): i for i, h in enumerate(names)}
        ids = np.full(n, -1, np.int64)
        with _fork_pool(min(n_workers, len(files["vertices"]))) as pool:
            for hits in pool.imap_unordered(_find_vertices, files["vertices"]):
                for i, vid in hits:
                    ids[i] = vid
        print(f"  {int((ids >= 0).sum()):,} hosts are CC vertices ({time.time() - t0:.0f} s)", flush=True)

        # 2. host ranks
        stats[:, 0:4] = _read_ranks(files["host_ranks"], _SHARED["rev_index"])[:, :4]

        # 3. degrees and arcs, over the hosts that are vertices
        owner = np.flatnonzero(ids >= 0)  # host index of each known vertex id, sorted by id
        owner = owner[np.argsort(ids[owner])]
        _SHARED["ids"] = ids[owner]
        in_deg, out_deg, pairs = np.zeros(len(owner), np.int64), np.zeros(len(owner), np.int64), []
        with _fork_pool(min(n_workers, len(files["edges"]))) as pool:
            for i_d, o_d, part in pool.imap_unordered(_scan_edges, files["edges"]):
                in_deg, out_deg = in_deg + i_d, out_deg + o_d
                pairs.append(part)
        stats[owner, 4], stats[owner, 5] = in_deg, out_deg
        arcs = np.concatenate(pairs) if pairs else np.empty((0, 2), np.int64)
        edges = np.unique(owner[arcs[:, 0]] * n + owner[arcs[:, 1]])
        print(f"  {len(edges):,} arcs among the hosts ({time.time() - t0:.0f} s)", flush=True)

        # 4. domain-level ranks, copied onto each host of the domain
        domains = [registered_domain(h) for h in names]
        unique = sorted(set(domains))
        if files["domain_ranks"]:
            ranks = _read_ranks(files["domain_ranks"], {reverse_host(d).encode("utf-8"): i for i, d in enumerate(unique)})
            position = {d: i for i, d in enumerate(unique)}
            stats[:, 6:11] = ranks[[position[d] for d in domains]]
        _SHARED.clear()

        meta = {"release": os.path.basename(os.path.normpath(cc_dir)), "n_hosts": n, "n_found": int(len(owner)), "n_edges": int(len(edges))}
        graph = cls(host_arr, stats, edges, meta)
        if out_path:
            graph.save(out_path)
            print(f"  saved to {out_path} ({time.time() - t0:.0f} s)", flush=True)
        return graph


# --------------------------------------------------------- the fields of a document


def corpus_field(doc: dict, field: str) -> Any:
    """The value of ``field`` (a key of :data:`CORPUS_FIELDS`) in a corpus document, under
    any of its names, the first that is not empty.  None when it is missing; a value that
    is not of the expected type counts as missing."""
    spec = CORPUS_FIELDS[field]
    values = [doc[name] for name in (field, *spec.other_names) if isinstance(doc.get(name), spec.types)]
    return next((v for v in values if v), values[0] if values else None)


def doc_url(doc: dict) -> Optional[str]:
    """The URL of a corpus document, or None."""
    return corpus_field(doc, "u") or None


def doc_langs(doc: dict) -> Tuple[List[str], List[float]]:
    """The OpenLID languages of a corpus document (most likely first) and their
    probabilities; two empty lists if it has none."""
    lid = corpus_field(doc, "openlid_v3") or {}
    return lid.get("lang") or [], lid.get("prob") or []


def most_common_lang(docs: Iterable[dict]) -> Tuple[Optional[str], int]:
    """The language that most of the corpus documents ``docs`` are in, by the first of
    their :func:`doc_langs`, and the number of those; ``(None, 0)`` if none has any."""
    counts = Counter(langs[0] for langs, _ in map(doc_langs, docs) if langs)
    return counts.most_common(1)[0] if counts else (None, 0)


def check_corpus_fields(docs: Sequence[dict]) -> List[str]:
    """The :data:`CORPUS_FIELDS` that none of the corpus documents ``docs`` has, after a
    warning telling which features are thus left empty."""
    missing = [field for field in CORPUS_FIELDS if docs and all(corpus_field(doc, field) is None for doc in docs)]
    if missing:
        print(
            f"Warning: none of the {len(docs):,} documents sampled has the following fields (or not of the expected type); "
            "the features that need them are skipped (None in every record):",
            *(f"   {' / '.join((field, *CORPUS_FIELDS[field].other_names))}: {', '.join(CORPUS_FIELDS[field].feats)}" for field in missing),
            sep="\n", file=sys.stderr, flush=True,
        )
    return missing


def sample_docs(index: ForwardIndex, doc_ids: np.ndarray, n: int = SAMPLE_SIZE, seed: int = 0) -> List[dict]:
    """``n`` of the documents ``doc_ids`` (all of them if there are fewer) drawn at random,
    the same for the same ``seed``, read back from the corpus with all their fields."""
    chosen = np.random.default_rng(seed).choice(len(doc_ids), size=min(n, len(doc_ids)), replace=False)
    return index.retrieve_docs_by_id(np.sort(doc_ids[chosen]), all_fields=True)


# -------------------------------------------------------------------- the extractor


class FeatureExtractor:
    """Feature extraction for the documents of a corpus in language ``lang_code`` (an
    OpenLID code such as ``nob_Latn``; None if it is not known, which leaves out the
    features relative to it).  The documents of a clustering run are processed by
    ``ClusteringResults.add_feats``, which finds the language by itself.

    ``pub_date`` toggles the estimation of the publication dates (``htmldate``).

    The rest serves features that are not part of the records of a run.
    ``lid``: the OpenLID-v3 fastText model (``openlid-v3.bin`` of the Hugging Face
    repository ``HPLT/OpenLID-v3``), as a path, a loaded model, or None for the
    ``OPENLID_MODEL`` environment variable; ``webgraph``: a :class:`WebGraph` or the
    path of its ``.npz`` file (None: no host features).  Both are loaded on first use.
    A passage passes :meth:`verify_lang` when the probability of the corpus language
    reaches ``lid_threshold``; passages are capped to ``passage_chars`` for the
    language check.
    """

    def __init__(
        self,
        lang_code: Optional[str] = None,
        lid: Any = None,
        webgraph: Any = None,
        lid_threshold: float = 0.5,
        passage_chars: int = 2000,
        pub_date: bool = True,
    ):
        self.lang_code = lang_code
        self._lid = lid if lid is not None else os.environ.get("OPENLID_MODEL")
        self._webgraph = webgraph
        self.lid_threshold = lid_threshold
        self.passage_chars = passage_chars
        self.pub_date = pub_date

    @property
    def lid(self) -> Any:
        if isinstance(self._lid, str):
            import fasttext

            self._lid = fasttext.load_model(self._lid)
        if self._lid is None:
            raise ValueError("No language identification model: pass lid=<path to openlid-v3.bin> or set OPENLID_MODEL")
        return self._lid

    @property
    def webgraph(self) -> Optional[WebGraph]:
        if isinstance(self._webgraph, str):
            self._webgraph = WebGraph.load(self._webgraph)
        return self._webgraph

    # -- language

    def _lang_probs(self, text: str, k: int) -> List[Tuple[str, float]]:
        text = " ".join(text.split())[: self.passage_chars]
        if not text:
            return []
        labels, probs = self.lid.predict(text, k=k)
        return [(label.removeprefix("__label__"), float(p)) for label, p in zip(labels, probs)]

    def predict_lang(self, text: str) -> Tuple[Optional[str], float]:
        """``(lang, prob)`` of the most likely language of ``text``."""
        best = self._lang_probs(text, 1)
        return best[0] if best else (None, 0.0)

    def lang_prob(self, text: str, lang_code: Optional[str] = None) -> float:
        """The OpenLID probability that ``text`` is in ``lang_code`` (default: the corpus language)."""
        lang_code = lang_code or self.lang_code
        if lang_code is None:
            raise ValueError("No language to look for: pass lang_code=<OpenLID code>")
        return sum(p for lang, p in self._lang_probs(text, 10) if lang == lang_code)

    def verify_lang(self, text: str, lang_code: Optional[str] = None) -> bool:
        """Whether ``text`` (a shared passage) is likely in ``lang_code`` (default: the
        corpus language): its probability reaches ``lid_threshold``."""
        return self.lang_prob(text, lang_code) >= self.lid_threshold

    # -- documents

    def extract_text_feats(self, doc: dict, lang_code: Optional[str] = None) -> dict:
        """Metadata and source-likelihood features of one corpus document (a JSON
        object with the fields of :data:`CORPUS_FIELDS`, which also tells the features
        that need each of them: they are None without it):

        - URL: ``url``, ``host``, ``domain`` (the registered domain), ``tld``,
          ``url_depth``, ``is_https``, ``url_has_query``, ``url_date`` (a date in the
          URL path);
        - size: ``n_chars``, ``n_words``, ``n_segments`` (newline-separated);
        - quality: ``wds_score`` (Web Docs Scorer, first of ``doc_scores``),
          ``bsc_edu``, ``finepdfs_edu``, ``jql_mean``, ``register_top`` and
          ``register_mt`` (web register labels; MT = machine translation),
          ``propella`` (LLM annotations);
        - duplication: ``minhash_cluster_size``;
        - language: ``lang_top`` and ``lang_prob`` (OpenLID document-level top language
          and probability of ``lang_code``), ``seg_lang_ratio`` (share of segments in
          ``lang_code``), ``html_lang``;
        - crawl: ``crawl_ts``, ``crawl_id``, ``crawl_source`` (``IA``/``CC``),
          ``mime_type``, ``warc_file`` and ``warc_offset`` (where the page is in the
          crawl), ``robots_allowed``, ``filter``, ``n_pii``;
        - ``pub_date``: htmldate's estimate from the ``xml`` field when present, else
          from the text, bounded by the crawl timestamp.
        """
        lang_code = lang_code or self.lang_code
        text, url = corpus_field(doc, "text") or "", doc_url(doc)
        host, parts = hostname(url), _split_url(url)
        langs, probs = doc_langs(doc)
        segs = corpus_field(doc, "seg_langs_openlid_v3")
        register, jql = corpus_field(doc, "web-register") or {}, corpus_field(doc, "jql")
        propella, scores = corpus_field(doc, "propella-4b") or {}, corpus_field(doc, "doc_scores")
        html_lang, ts, warc = corpus_field(doc, "htmllang"), corpus_field(doc, "ts"), corpus_field(doc, "f") or ""
        pii = corpus_field(doc, "pii")
        return {
            "url": url,
            "host": host,
            "domain": registered_domain(host) if host else None,
            "tld": host.rsplit(".", 1)[-1] if host and "." in host else None,
            "url_depth": sum(1 for p in parts.path.split("/") if p) if parts else None,
            "is_https": parts.scheme.lower() == "https" if parts else None,
            "url_has_query": bool(parts.query) if parts else None,
            "url_date": url_date(url),
            "n_chars": len(text),
            "n_words": len(text.split()),
            "n_segments": text.count("\n") + 1 if text else 0,
            "wds_score": float(scores[0]) if scores else None,
            "bsc_edu": corpus_field(doc, "bsc-edu"),
            "finepdfs_edu": corpus_field(doc, "finepdfs-edu"),
            "jql_mean": sum(jql.values()) / len(jql) if jql else None,
            "register_top": max(register, key=register.get) if register else None,
            "register_mt": register.get("MT"),
            "propella": {k: v for k, v in propella.items() if k != "one_sentence_description"} or None,
            "minhash_cluster_size": corpus_field(doc, "cluster_size"),
            "lang_top": langs[0] if langs else None,
            "lang_prob": (float(probs[langs.index(lang_code)]) if lang_code in langs else 0.0) if langs and lang_code else None,
            "seg_lang_ratio": segs.count(lang_code) / len(segs) if segs and lang_code else None,
            "html_lang": html_lang[0] if isinstance(html_lang, list) and html_lang else html_lang or None,
            "crawl_ts": ts,
            "crawl_id": corpus_field(doc, "crawl_id"),
            "crawl_source": "IA" if "WIDE" in warc else "CC" if "CC-MAIN" in warc else None,
            "mime_type": corpus_field(doc, "c"),
            "warc_file": warc or None,
            "warc_offset": corpus_field(doc, "o"),
            "robots_allowed": corpus_field(doc, "allowed"),
            "filter": corpus_field(doc, "filter"),
            "n_pii": len(pii) if pii is not None else None,
            "pub_date": find_pub_date(text, doc.get("xml"), url, ts) if self.pub_date else None,
        }

    def extract_graph_feats(self, hosts: Iterable[str]) -> Tuple[Dict[str, Optional[dict]], List[Tuple[str, str]]]:
        """``(host features, links)`` of the given hosts: :meth:`WebGraph.host_feats` of
        each (None without a web graph or for hosts outside it) and the directed
        pairs ``(a, b)`` with a hyperlink from a to b."""
        names, graph = sorted({h for h in hosts if h}), self.webgraph
        if graph is None:
            return {h: None for h in names}, []
        return {h: graph.host_feats(h) for h in names}, graph.links_among(names)


# ------------------------------------------------------------- the records of a run


def unit_name(corpus_file: str) -> str:
    """The name of a corpus file without directory and ``.jsonl[.zst|.gz]`` suffix."""
    name = os.path.basename(corpus_file)
    return next((name[: -len(s)] for s in CORPUS_SUFFIXES if name.endswith(s)), name)


def clustered_docs(run_dir: str, n_docs: int) -> np.ndarray:
    """The internal ids, increasing, of the documents that are in at least one cluster
    of a run over ``n_docs`` documents: those of its edges."""
    clustered = np.zeros(n_docs, dtype=bool)
    for _, edges in iter_edges(run_dir):
        clustered[edges["doc1"]] = True
        clustered[edges["doc2"]] = True
    return np.flatnonzero(clustered)


def _edge_ranges(run_dir: str) -> List[List[int]]:
    """``[range, number of edges]`` of every completed range of a run: what its
    features were made from."""
    return [[r, n] for r, _, _, n in _chunks(run_dir)]


def _records_file(feats_dir: str, part: int) -> str:
    return os.path.join(feats_dir, f"part-{part:05d}.jsonl.zst")


def _lookup_file(feats_dir: str, part: int) -> str:
    return os.path.join(feats_dir, f"part-{part:05d}.npy")


def _write_or_check_params(feats_dir: str, params: dict) -> None:
    """Record the ``params`` of an extraction in ``feats_dir``, or check that they are
    those of the one it holds."""
    path = os.path.join(feats_dir, FEATS_PARAMS_FILE)
    if not os.path.isfile(path):
        write_atomic(path, json.dumps(params).encode("utf-8"))
        return
    with open(path, "r", encoding="utf-8") as f:
        existing = json.load(f)
    differing = [k for k in params if existing.get(k) != params[k]]
    if differing:
        raise ValueError(
            f"{feats_dir} holds features made with other settings or edges ({', '.join(differing)}); "
            "pass delete_existing=True to replace them (feats.sh: fresh)"
        )


def write_doc_feats(
    run_dir: str,
    index: ForwardIndex,
    range_size: int,
    lang_code: Optional[str] = None,
    pub_date: bool = True,
    n_workers: Optional[int] = None,
    job: int = 0,
    n_jobs: int = 1,
    delete_existing: bool = False,
    docs_per_part: int = DOCS_PER_PART,
) -> None:
    """Write the records of the documents that are in at least one cluster of the run
    ``run_dir``, made from ``index`` in ranges of ``range_size`` documents, into its
    ``doc_feats`` subdirectory (see the module docstring).  This is the work of
    ``ClusteringResults.add_feats``, which documents the options."""
    if not 0 <= job < n_jobs:
        raise ValueError(f"job must lie in [0, {n_jobs})")
    if docs_per_part < 1:
        raise ValueError("docs_per_part must be at least 1")
    if delete_existing and n_jobs > 1:
        raise ValueError("delete_existing is for a single job: several would delete each other's features")
    _check_packages(pub_date)
    n_ranges = -(-index.num_documents // range_size)
    n_missing = n_ranges - len(completed_ranges(run_dir))
    if n_missing:
        raise ValueError(f"The clustering of {run_dir} is not complete ({n_missing} of {n_ranges} ranges missing): finish it first")
    doc_ids = clustered_docs(run_dir, index.num_documents)
    locations = index.doc_locations(doc_ids)
    if np.any(locations["file"] == NO_FILE):
        raise ValueError(f"{index.index_dir} did not record where its documents are in the corpus files: rebuild it")
    sample = sample_docs(index, doc_ids)  # the same one for every job
    check_corpus_fields(sample)
    if lang_code is None:
        lang_code = _corpus_lang(sample)
    doc_ids = doc_ids[np.lexsort((locations["offset"], locations["file"]))]
    n_parts = -(-len(doc_ids) // docs_per_part)

    feats_dir = os.path.join(run_dir, DOC_FEATS_DIR)
    if delete_existing and os.path.isdir(feats_dir):
        shutil.rmtree(feats_dir)
    _write_or_check_params(
        feats_dir,
        {
            "format": FEATS_FORMAT, "lang_code": lang_code, "pub_date": pub_date, "docs_per_part": docs_per_part,
            "n_docs": len(doc_ids), "n_parts": n_parts, "ranges": _edge_ranges(run_dir),
        },
    )
    todo = [p for p in range(job, n_parts, n_jobs) if not os.path.isfile(_lookup_file(feats_dir, p))]
    n_workers = n_workers or n_cpus()
    print(
        f"Job {job}/{n_jobs}: {len(todo)} of {n_parts} parts of {docs_per_part:,} documents to process with {n_workers} workers "
        f"({len(doc_ids):,} documents in at least one cluster)", flush=True,
    )
    if todo:
        tasks = [
            (index.index_dir, feats_dir, p, doc_ids[p * docs_per_part : (p + 1) * docs_per_part], lang_code, pub_date) for p in todo
        ]
        index_builder._run_pool(min(n_workers, len(tasks)), _extract_part, tasks, "parts")
    print(f"Job {job}/{n_jobs} done.", flush=True)


def _check_packages(pub_date: bool) -> None:
    """Fail, or warn, before an extraction rather than write it without the features of a
    missing package."""
    if pub_date:
        try:
            import htmldate  # noqa: F401
        except ImportError as e:
            raise ImportError("htmldate, which estimates the publication dates, is not installed: install it or pass pub_date=False") from e
    registered_domain("example.org")  # looks tldextract up
    if not _tldextract:
        print("Warning: tldextract is not installed, the registered domains are approximate", file=sys.stderr, flush=True)


def _corpus_lang(sample: Sequence[dict]) -> Optional[str]:
    """:func:`most_common_lang` of a sample of the corpus, reported; None, after a
    warning, if its documents have no language."""
    lang, n = most_common_lang(sample)
    if lang is not None:
        print(f"Language of the corpus: {lang} ({n:,} of the {len(sample):,} documents sampled)", flush=True)
    elif sample:
        print(
            "Warning: the language of the corpus is not known, no document sampled has one: lang_prob and seg_lang_ratio "
            "are skipped (None in every record); pass lang_code=<OpenLID code> to set it", file=sys.stderr, flush=True,
        )
    return lang


def _extract_part(task) -> None:
    """Pool job: the records of the documents ``doc_ids`` (in the order of the corpus),
    then the array locating them, which marks the part as done."""
    index_dir, feats_dir, part, doc_ids, lang_code, pub_date = task
    extractor = FeatureExtractor(lang_code, pub_date=pub_date)
    lines: List[bytes] = []
    with ForwardIndex(index_dir) as index:
        corpus_names = [unit_name(path) for path in index.corpus_files]
        for start in range(0, len(doc_ids), indexes.TEXT_CHUNK):
            ids = doc_ids[start : start + indexes.TEXT_CHUNK]
            files = index.doc_locations(ids)["file"].tolist()
            for name, file, doc in zip(index.doc_names(ids), files, index.retrieve_docs_by_id(ids, all_fields=True)):
                doc.pop("xml", None)  # the publication dates are estimated from the plain text
                lines.append(orjson.dumps({"id": name, "corpus_file": corpus_names[file], **extractor.extract_text_feats(doc)}))
    lookup = np.empty(len(lines), dtype=LOOKUP_DTYPE)
    lookup["doc"], lookup["length"] = doc_ids, [len(line) for line in lines]
    lookup["offset"] = np.cumsum([0] + [len(line) + 1 for line in lines[:-1]])
    path = _records_file(feats_dir, part)
    tmp = _tmp_name(path)
    seekable.write_seekable(tmp, seekable.iter_blocks(b"".join(line + b"\n" for line in lines)), kind="zst")
    os.replace(tmp, path)
    buffer = io.BytesIO()
    np.save(buffer, lookup)
    write_atomic(_lookup_file(feats_dir, part), buffer.getvalue())


class DocFeatures:
    """The records written by :func:`write_doc_feats` for the run
    ``run_dir``: one dictionary per document in at least one cluster, with its name
    (``id``), its corpus file (``corpus_file``) and the fields of
    :meth:`FeatureExtractor.extract_text_feats`.  ``params`` are the settings of the
    extraction, ``doc_ids`` the internal ids of the documents, increasing.

    Iterating yields every record, in the order of the corpus, read from disk as it
    goes; only the locations of the records are held in memory (about 25 bytes per
    document).  ``FileNotFoundError`` if the run has no features, ``ValueError`` if
    they are incomplete or were made from other edges than those of the run."""

    def __init__(self, run_dir: str):
        self._dir = os.path.join(run_dir, DOC_FEATS_DIR)
        path = os.path.join(self._dir, FEATS_PARAMS_FILE)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{run_dir} has no document features: extract them first (ClusteringResults.add_feats, olivia/feats.sh)")
        with open(path, "r", encoding="utf-8") as f:
            self.params = json.load(f)
        if self.params["format"] != FEATS_FORMAT or self.params["ranges"] != _edge_ranges(run_dir):
            raise ValueError(
                f"The features of {self._dir} are out of date (older format, or other edges): "
                "extract them again with delete_existing=True (feats.sh: fresh)"
            )
        self._n_parts = self.params["n_parts"]
        missing = [p for p in range(self._n_parts) if not os.path.isfile(_lookup_file(self._dir, p))]
        if missing:
            raise ValueError(
                f"{len(missing)} of the {self._n_parts} parts of {self._dir} are missing (e.g. {missing[0]}): "
                "run the extraction again to complete it"
            )
        lookups = [np.load(_lookup_file(self._dir, p)) for p in range(self._n_parts)]
        lookup = np.concatenate(lookups) if lookups else np.empty(0, dtype=LOOKUP_DTYPE)
        self._stream_ids = lookup["doc"].astype(np.int64)  # in the order of iteration
        order = np.argsort(self._stream_ids)
        self.doc_ids = self._stream_ids[order]
        self._locations = np.empty(len(lookup), dtype=LOCATION_DTYPE)  # by doc id; the file is the part
        self._locations["file"] = np.repeat(np.arange(self._n_parts), np.array([len(part) for part in lookups], dtype=np.int64))[order]
        self._locations["offset"], self._locations["length"] = lookup["offset"][order], lookup["length"][order]

    def __len__(self) -> int:
        return len(self.doc_ids)

    def __contains__(self, doc_id: object) -> bool:
        return bool(_find(self.doc_ids, np.array([doc_id]))[1][0])

    def __iter__(self) -> Iterator[dict]:
        for part in range(self._n_parts):
            for line in utils.stream_lines(_records_file(self._dir, part)):
                yield orjson.loads(line)

    def get(self, doc_ids: Sequence[int]) -> List[dict]:
        """The records of several documents (internal ids), in the order given, in one
        read grouped by part.  ``KeyError`` for a document that is in no cluster."""
        ids = np.asarray(doc_ids, dtype=np.int64)
        positions, found = _find(self.doc_ids, ids)
        if not found.all():
            raise KeyError(f"document {int(ids[~found][0])} is in no cluster: it has no features")
        locations = self._locations[positions]
        records: List[dict] = [{}] * len(ids)
        for part in np.unique(locations["file"]).tolist():
            ks = np.flatnonzero(locations["file"] == part)
            spans = list(zip(locations["offset"][ks].tolist(), locations["length"][ks].tolist()))
            for k, line in zip(ks.tolist(), utils.read_lines_at(_records_file(self._dir, part), spans)):
                records[k] = orjson.loads(line)
        return records

    def to_frame(self, fields: Optional[Sequence[str]] = None):
        """The records as a pandas DataFrame with one row per document, indexed by
        internal id (increasing, as in the arrays of ``ClusteringResults``, e.g.
        ``results.clusters_per_doc()[frame.index]``).  ``fields`` selects the columns:
        all of them take several GB of memory for millions of documents."""
        import pandas as pd

        columns: Optional[Dict[str, list]] = None if fields is None else {field: [] for field in fields}
        for record in self:
            if columns is None:
                columns = {field: [] for field in record}
            for field, values in columns.items():
                values.append(record[field])
        return pd.DataFrame(columns or {}, index=pd.Index(self._stream_ids, name="doc_id")).sort_index()
