"""Features for guessing the original *source* of a passage shared by several documents.

Given the clusters found by the clustering step (sets of documents sharing a
passage), this module gathers for every cluster the evidence needed to decide which
member is most likely the original: document-level features (length, quality
estimates, minhash duplicate count, language scores, crawl time, publication date,
URL shape), the authority of each member's host in the Common Crawl (CC) web graph,
and the hyperlinks between the members' hosts.

Input: a JSONL file of clusters, each with the *character* span of the passage in
each member's text (a member may also be a bare document id: its whole text is the
passage then)::

    {"id": "c123", "docs": [{"id": "a269c20b...", "start": 120, "end": 1850}, ...]}

Output (``out_dir/feats/*.jsonl``): one record per cluster::

    {"cluster_id": "c123", "lang_ok": true, "passage_lang": "nob_Latn", "passage_lang_prob": 0.99,
     "n_docs": 2, "n_found": 2, "missing": [],
     "docs": {"a269c20b...": {"url": ..., "host": ..., "span": [120, 1850], ..., "host_feats": {...}}, ...},
     "links": [["a269c20b...", "..."]]}      # the host of the first links to the host of the second

A cluster whose passage is not in the corpus language is written as
``{"cluster_id": ..., "skipped": "lang", ...}``: its original is probably not in the corpus.

How the work is distributed
---------------------------
Corpus files are zstd streams without random access, so looking up the members of
one cluster would mean reading the whole corpus.  Instead the corpus is read
**once**, in two phases, each split statically over ``n_jobs`` identical jobs (job
``j`` takes the units number ``j, j + n_jobs, ...``; the jobs share ``out_dir`` and
nothing else, e.g. a job array on a cluster, or several processes on one machine):

1. ``scan`` -- one unit per corpus file (``n_workers`` files at a time within a
   job).  The file is streamed; every document that is a member of some cluster
   yields one small record per membership in ``docs/<file>.jsonl``: its text
   features, the span of the passage and the language identified on the passage
   (the texts themselves are not kept).  The hosts of all the documents of the file
   go to ``hosts/<file>.txt``, written last: that file marks the unit as done.
2. ``assemble`` -- one unit per job.  The job reads every ``docs/*.jsonl``, keeps
   the records of its clusters (number ``j`` modulo ``n_jobs``), groups them by
   cluster, looks up the host features and links, and writes
   ``feats/<j>-of-<n_jobs>.jsonl``.

Every unit skips itself when its output exists (outputs are written through a
temporary file and a rename), so a stopped run is resumed by running the same
command again.  The number of files is ``2 * n_corpus_files + n_jobs``, whatever
the number of clusters.  On one machine ``phase="all"`` does both phases; across
machines run ``phase="scan"`` in every job, then ``phase="assemble"`` in every
job (the web graph can be built from ``hosts/`` in between, see :class:`WebGraph`).

Components: :class:`FeatureExtractor` (the feature computations and the driver),
:class:`WebGraph` (the CC host graph reduced to the corpus hosts, built once with
:meth:`WebGraph.build` from the release fetched by :func:`cc_download_script`),
the corpus scanner :func:`scan_file` and the two phases :func:`scan` and :func:`assemble`.
"""

from __future__ import annotations

import gzip
import json
import multiprocessing as mp
import os
import re
import sys
import time
from collections import defaultdict
from html import escape
from typing import Any, Container, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlsplit

import numpy as np
import orjson

from . import utils

CC_RELEASE = "cc-main-2025-oct-nov-dec"
CC_BASE_URL = "https://data.commoncrawl.org/projects/hyperlinkgraph"
CORPUS_SUFFIXES = (".jsonl.zst", ".jsonl.gz", ".jsonl")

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



def write_atomic(path: str, data: bytes) -> None:
    """Write ``data`` to ``path`` through a temporary file and a rename, so that a
    reader never sees a partial file and concurrent writers of the same content are
    harmless."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


# ----------------------------------------------------------------- hosts and dates


def hostname(url: Optional[str]) -> Optional[str]:
    """The lower-case host of ``url`` without trailing dot, or None."""
    try:
        host = urlsplit(url).hostname if url else None
    except ValueError:
        return None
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
    if len(labels) > 2 and len(labels[-1]) == 2 and labels[-2] in _COMMON_SLDS:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


_URL_DATE_RE = re.compile(r"(?:^|[/_-])((?:19|20)\d\d)[/-](0[1-9]|1[0-2])(?:[/-](0[1-9]|[12]\d|3[01]))?(?=[/_.-]|$)")


def url_date(url: Optional[str]) -> Optional[str]:
    """A ``YYYY-MM[-DD]`` date in the path of ``url`` (``/2015/06/18/title``), or None."""
    m = _URL_DATE_RE.search(urlsplit(url).path) if url else None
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


# ------------------------------------------------------------------- corpus scanning

_ID_RE = re.compile(rb'"id"\s*:\s*"([^"\\]*)"')
_HOST_RE = re.compile(rb'"u"\s*:\s*"[A-Za-z][A-Za-z0-9+.-]*://([^/"?#\\:]+)')


def _host_in(line: bytes) -> Optional[str]:
    m = _HOST_RE.search(line)
    return m.group(1).decode("utf-8", "replace").lower().rstrip(".") if m else None


def scan_file(
    path: str, wanted: Container[bytes], hosts: Optional[Set[str]] = None, fields_to_skip: Iterable[str] = ()
) -> Iterator[Tuple[str, dict]]:
    """Yield ``(id, document)`` for the documents of a corpus file whose id (as bytes)
    is in ``wanted``, without the ``fields_to_skip``.  A regular expression finds
    the candidate ids of a line so that only lines of interest are parsed (a line
    without any ``"id": "..."`` is parsed to be sure); the parsed id is verified.
    When ``hosts`` is given, the host of every document's URL (``u``) is added to it."""
    skip = tuple(fields_to_skip)
    for line in utils.stream_lines(path):
        if hosts is not None and (host := _host_in(line)):
            hosts.add(host)
        candidates = _ID_RE.findall(line)
        if not candidates and line.strip():
            candidates = [str(orjson.loads(line).get("id", "")).encode("utf-8")]
        if any(c in wanted for c in candidates):
            doc = orjson.loads(line)
            for field in skip:
                doc.pop(field, None)
            key = str(doc.get("id", "")).encode("utf-8")
            if key in wanted:
                yield key.decode("utf-8"), doc


def _file_docs(path: str) -> List[dict]:
    return [doc for _, doc in scan_file(path, _SHARED["wanted"], fields_to_skip=_SHARED["fields_to_skip"])]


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



# -------------------------------------------------------------------- the extractor


class FeatureExtractor:
    """Feature extraction for the clusters of a corpus in language ``lang_code`` (an
    OpenLID code such as ``nob_Latn``).

    ``lid``: the OpenLID-v3 fastText model (``openlid-v3.bin`` of the Hugging Face
    repository ``HPLT/OpenLID-v3``), as a path, a loaded model, or None for the
    ``OPENLID_MODEL`` environment variable; ``webgraph``: a :class:`WebGraph` or the
    path of its ``.npz`` file (None: no host features).  Both are loaded on first use.
    A passage passes :meth:`verify_lang` when the probability of the corpus language
    reaches ``lid_threshold``; passages are capped to ``passage_chars`` for the
    language check; ``pub_date`` toggles ``htmldate``.
    """

    def __init__(
        self,
        lang_code: str,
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

    # -- corpus access

    def stream_from_corpus(
        self, doc_ids: Iterable[Any], corpus_files: Sequence[str], fields_to_skip: Iterable[str] = ("xml",), n_workers: Optional[int] = None
    ) -> Iterator[dict]:
        """Yield the JSON documents of ``doc_ids`` found in the corpus files (compressed
        or plain JSONL), without the ``fields_to_skip``, scanning the files in parallel
        (``n_workers`` processes, default all the CPUs).  Missing documents are
        silently absent."""
        wanted, files, skip = {str(d).encode("utf-8") for d in doc_ids}, list(corpus_files), tuple(fields_to_skip)
        if not wanted or not files:
            return
        _SHARED.update(wanted=wanted, fields_to_skip=skip)
        with _fork_pool(min(n_workers or n_cpus(), len(files))) as pool:
            for docs in pool.imap_unordered(_file_docs, files):
                yield from docs
        _SHARED.clear()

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
        return sum(p for lang, p in self._lang_probs(text, 10) if lang == lang_code)

    def verify_lang(self, text: str, lang_code: Optional[str] = None) -> bool:
        """Whether ``text`` (a shared passage) is likely in ``lang_code`` (default: the
        corpus language): its probability reaches ``lid_threshold``."""
        return self.lang_prob(text, lang_code) >= self.lid_threshold

    # -- documents

    def extract_text_feats(self, doc: dict, lang_code: Optional[str] = None) -> dict:
        """Source-likelihood features of one corpus document (an HPLT-style JSON
        object; fields missing from other corpora give None):

        - URL: ``url``, ``host``, ``tld``, ``url_depth``, ``is_https``,
          ``url_has_query``, ``url_date`` (a date in the URL path);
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
          ``robots_allowed``, ``filter``, ``n_pii``;
        - ``pub_date``: htmldate's estimate from the ``xml`` field when present, else
          from the text, bounded by the crawl timestamp.
        """
        lang_code = lang_code or self.lang_code
        text, url = doc.get("text") or "", doc.get("u") or doc.get("url")
        host, parts = hostname(url), urlsplit(url) if url else None
        lid = doc.get("openlid_v3") or doc.get("openlid_v2") or {}
        langs, probs = lid.get("lang") or [], lid.get("prob") or []
        segs = doc.get("seg_langs_openlid_v3") or doc.get("seg_langs") or []
        register, jql = doc.get("web-register") or {}, doc.get("jql") or {}
        propella, scores = doc.get("propella-4b") or {}, doc.get("doc_scores") or []
        html_lang, ts, warc = doc.get("htmllang"), doc.get("ts"), doc.get("f") or ""
        return {
            "url": url,
            "host": host,
            "tld": host.rsplit(".", 1)[-1] if host and "." in host else None,
            "url_depth": sum(1 for p in parts.path.split("/") if p) if parts else None,
            "is_https": parts.scheme.lower() == "https" if parts else None,
            "url_has_query": bool(parts.query) if parts else None,
            "url_date": url_date(url),
            "n_chars": len(text),
            "n_words": len(text.split()),
            "n_segments": text.count("\n") + 1 if text else 0,
            "wds_score": float(scores[0]) if scores else None,
            "bsc_edu": doc.get("bsc-edu"),
            "finepdfs_edu": doc.get("finepdfs-edu"),
            "jql_mean": sum(jql.values()) / len(jql) if jql else None,
            "register_top": max(register, key=register.get) if register else None,
            "register_mt": register.get("MT"),
            "propella": {k: v for k, v in propella.items() if k != "one_sentence_description"} or None,
            "minhash_cluster_size": doc.get("cluster_size"),
            "lang_top": langs[0] if langs else None,
            "lang_prob": float(probs[langs.index(lang_code)]) if lang_code in langs else (0.0 if langs else None),
            "seg_lang_ratio": segs.count(lang_code) / len(segs) if segs else None,
            "html_lang": html_lang[0] if isinstance(html_lang, list) and html_lang else html_lang or None,
            "crawl_ts": ts,
            "crawl_id": doc.get("crawl_id"),
            "crawl_source": "IA" if "WIDE" in warc else "CC" if "CC-MAIN" in warc else None,
            "robots_allowed": doc.get("allowed"),
            "filter": doc.get("filter"),
            "n_pii": len(doc["pii"]) if doc.get("pii") is not None else None,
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

    # -- clusters

    def cluster_feats(self, cluster: dict, records: Sequence[dict]) -> dict:
        """The output record of one cluster (see the module docstring) from the scan
        ``records`` of its members found in the corpus.  The cluster is skipped when
        no member is found or when the longest passage is not in the corpus language
        (``passage_lang_prob``, computed by the scan); the links are the host links
        expanded to document pairs."""
        doc_ids = [d["id"] if isinstance(d, dict) else d for d in cluster["docs"]]
        found = {r["doc_id"]: r for r in records}
        result = {"cluster_id": cluster["id"], "n_docs": len(doc_ids), "n_found": len(found), "missing": [d for d in doc_ids if d not in found]}
        if not found:
            return {**result, "skipped": "no_docs"}
        longest = max(found.values(), key=lambda r: r["span_chars"])
        result.update(passage_lang=longest["passage_lang"], passage_lang_prob=longest["passage_lang_prob"], passage_chars=longest["span_chars"])
        if longest["passage_lang_prob"] < self.lid_threshold:
            return {**result, "skipped": "lang"}
        host_of = {d: r["feats"]["host"] for d, r in found.items()}
        host_feats, host_links = self.extract_graph_feats(host_of.values())
        docs_by_host = defaultdict(list)
        for d, h in host_of.items():
            docs_by_host[h].append(d)
        result["lang_ok"] = True
        result["docs"] = {d: {**r["feats"], "span": r["span"], "span_chars": r["span_chars"], "host_feats": host_feats.get(host_of[d])} for d, r in found.items()}
        result["links"] = [[a, b] for src, dst in host_links for a in docs_by_host[src] for b in docs_by_host[dst]]
        return result

    def extract_feats(
        self,
        clusters_file: str,
        corpus_files: Sequence[str],
        out_dir: str,
        phase: str = "all",
        job: int = 0,
        n_jobs: int = 1,
        n_workers: Optional[int] = None,
        fields_to_skip: Iterable[str] = ("xml",),
    ) -> None:
        """Write the features of the clusters of ``clusters_file`` (JSONL) into
        ``out_dir/feats/`` after one pass over the corpus files (see the module
        docstring).  ``phase``: ``"scan"``, ``"assemble"`` or ``"all"``; this call is
        job ``job`` of ``n_jobs`` identical ones sharing ``out_dir`` (every job runs
        ``"scan"`` first, ``"assemble"`` once they are all done); ``n_workers``
        processes scan files in parallel within a job.  Units whose output exists are
        skipped, so a stopped run is resumed by calling again."""
        if phase not in ("scan", "assemble", "all"):
            raise ValueError(f"phase must be 'scan', 'assemble' or 'all', not {phase!r}")
        files = {unit_name(path): path for path in corpus_files}
        if len(files) != len(corpus_files):
            raise ValueError("Two corpus files share a name")
        clusters = read_clusters(clusters_file)
        if phase in ("scan", "all"):
            scan(self, clusters, files, out_dir, job, n_jobs, n_workers, fields_to_skip)
        if phase in ("assemble", "all"):
            assemble(self, clusters, files, out_dir, job, n_jobs)


# ---------------------------------------------------------------- the two phases


def unit_name(corpus_file: str) -> str:
    """The name of a corpus file without directory and ``.jsonl[.zst|.gz]`` suffix."""
    name = os.path.basename(corpus_file)
    return next((name[: -len(s)] for s in CORPUS_SUFFIXES if name.endswith(s)), name)


def read_clusters(clusters_file: str) -> List[dict]:
    return [orjson.loads(line) for line in utils.stream_lines(clusters_file) if line.strip()]


def memberships_of(clusters: Sequence[dict]) -> Dict[bytes, List[Tuple[int, int, int]]]:
    """doc id (bytes) -> ``[(cluster number, start, end), ...]`` (``-1, -1`` without a span)."""
    memberships: Dict[bytes, list] = defaultdict(list)
    for nr, cluster in enumerate(clusters):
        for d in cluster["docs"]:
            d = d if isinstance(d, dict) else {"id": d}
            start, end = d.get("start"), d.get("end")
            span = (int(start), int(end)) if start is not None and end is not None else (-1, -1)
            memberships[str(d["id"]).encode("utf-8")].append((nr, *span))
    return dict(memberships)


def scan(
    extractor: FeatureExtractor,
    clusters: Sequence[dict],
    files: Dict[str, str],
    out_dir: str,
    job: int = 0,
    n_jobs: int = 1,
    n_workers: Optional[int] = None,
    fields_to_skip: Iterable[str] = ("xml",),
) -> None:
    """Scan the corpus files number ``job, job + n_jobs, ...`` (``n_workers`` at a
    time), skipping those whose ``hosts/<file>.txt`` exists."""
    _SHARED.update(extractor=extractor, memberships=memberships_of(clusters), out_dir=out_dir, fields_to_skip=tuple(fields_to_skip))
    mine = [(name, files[name]) for name in list(files)[job::n_jobs] if not os.path.isfile(_hosts_file(out_dir, name))]
    print(f"Job {job} of {n_jobs}: scanning {len(mine)} corpus files", flush=True)
    extractor.lid  # load the model once, before forking
    if mine:
        with _fork_pool(min(n_workers or n_cpus(), len(mine))) as pool:
            pool.starmap(_scan_file, mine, chunksize=1)
    _SHARED.clear()


def _docs_file(out_dir: str, name: str) -> str:
    return os.path.join(out_dir, "docs", f"{name}.jsonl")


def _hosts_file(out_dir: str, name: str) -> str:
    return os.path.join(out_dir, "hosts", f"{name}.txt")


def _scan_file(name: str, path: str) -> None:
    """One record per (member document, cluster) of a corpus file -- its text features,
    span and the language of its passage -- to ``docs/<file>.jsonl``; the hosts of all
    its documents to ``hosts/<file>.txt`` (written last: the done marker)."""
    extractor, memberships, out_dir = _SHARED["extractor"], _SHARED["memberships"], _SHARED["out_dir"]
    t0, hosts, n_docs = time.time(), set(), 0
    os.makedirs(os.path.join(out_dir, "docs"), exist_ok=True)
    tmp = f"{_docs_file(out_dir, name)}.tmp"
    with open(tmp, "wb") as out:
        for doc_id, doc in scan_file(path, memberships, hosts, _SHARED["fields_to_skip"]):
            text, feats, n_docs = doc.get("text") or "", extractor.extract_text_feats(doc), n_docs + 1
            for cluster, start, end in memberships[doc_id.encode("utf-8")]:
                passage = text[start:end] if start >= 0 else text
                lang, prob = extractor.predict_lang(passage)
                record = {
                    "cluster": cluster,
                    "doc_id": doc_id,
                    "span": [start, end] if start >= 0 else None,
                    "span_chars": len(passage),
                    "passage_lang": lang,
                    "passage_lang_prob": prob if lang == extractor.lang_code else extractor.lang_prob(passage),
                    "feats": feats,
                }
                out.write(orjson.dumps(record) + b"\n")
    os.replace(tmp, _docs_file(out_dir, name))
    write_atomic(_hosts_file(out_dir, name), "\n".join(sorted(hosts)).encode("utf-8"))
    print(f"Scanned {name}: {n_docs:,} member documents, {len(hosts):,} hosts ({time.time() - t0:.0f} s)", flush=True)


def assemble(extractor: FeatureExtractor, clusters: Sequence[dict], files: Dict[str, str], out_dir: str, job: int = 0, n_jobs: int = 1) -> None:
    """Write ``feats/<job>-of-<n_jobs>.jsonl``: the records of the clusters number
    ``job, job + n_jobs, ...`` from the scan records of every corpus file (each job
    reads them all).  Refuses to start before every corpus file is scanned."""
    out_path = os.path.join(out_dir, "feats", f"{job:04d}-of-{n_jobs:04d}.jsonl")
    if os.path.isfile(out_path):
        print(f"{out_path} exists, nothing to do", flush=True)
        return
    pending = [name for name in files if not os.path.isfile(_hosts_file(out_dir, name))]
    if pending:
        raise RuntimeError(f"{len(pending)} corpus files are not scanned yet (e.g. {pending[0]}): run phase='scan' to completion first")
    if extractor.webgraph is None:
        print("Warning: no web graph, the host features and links will be empty", file=sys.stderr, flush=True)
    t0 = time.time()
    records: Dict[int, List[dict]] = defaultdict(list)
    for name in files:
        for line in utils.stream_lines(_docs_file(out_dir, name)):
            record = orjson.loads(line)
            if record["cluster"] % n_jobs == job:
                records[record["cluster"]].append(record)
    results = [extractor.cluster_feats(clusters[nr], records.get(nr, [])) for nr in range(job, len(clusters), n_jobs)]
    write_atomic(out_path, b"".join(orjson.dumps(r) + b"\n" for r in results))
    n_skipped = sum("skipped" in r for r in results)
    print(f"Job {job} of {n_jobs}: {len(results):,} clusters assembled, {n_skipped:,} skipped ({time.time() - t0:.0f} s)", flush=True)


def read_features(out_dir: str) -> Iterator[dict]:
    """The cluster records of a run (all ``feats/*.jsonl`` files)."""
    feats_dir = os.path.join(out_dir, "feats")
    for path in utils.get_filtered_files(feats_dir, file_suffixes=(".jsonl",)) if os.path.isdir(feats_dir) else []:
        yield from (orjson.loads(l) for l in utils.stream_lines(path) if l.strip())


def collect_hosts(out_dir: str) -> Set[str]:
    """The hosts of the scanned corpus files of a run (``hosts/*.txt``), e.g. for :meth:`WebGraph.build`."""
    hosts_dir = os.path.join(out_dir, "hosts")
    hosts: Set[str] = set()
    for path in utils.get_filtered_files(hosts_dir, file_suffixes=(".txt",)) if os.path.isdir(hosts_dir) else []:
        with open(path, encoding="utf-8") as f:
            hosts.update(line.strip() for line in f if line.strip())
    return hosts
