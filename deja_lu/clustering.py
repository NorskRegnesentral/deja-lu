"""Extracting text-reuse edges between the documents of a final forward index.

The goal is a *provenance graph* of the corpus: which documents share which passage.
This module produces its **edges**: for every document ``d``, one record per passage
it shares with another document ``e``, with the passage's span in both documents
(:data:`EDGE_DTYPE`; character offsets, the end being an estimate, see
``comparators.approximate_ends``).  Grouping edges into clusters is a later step.

Algorithm, per document ``d``
-----------------------------
1. Read the forward entries of ``d`` and gather the document frequency ``df`` of
   their fingerprints.  The index has dropped its singletons (``min_df >= 2``, see
   ``indexes.py``), so every fingerprint is shared by at least two documents and
   ``df`` is a small array;
   those found in more than ``max_df`` documents are boilerplate, the rest are
   *eligible*.
2. **Seeds** (:class:`SeedExtractor`).  A shared passage of ``n`` fingerprints is
   found through a few of them: the default :class:`WindowMinDf` slides a window of
   ``omega`` consecutive eligible fingerprints over the document and keeps the least
   common one of each window — the rarest fingerprints have the fewest
   coincidental sharers.  :class:`AllFingerprints` lets every eligible
   fingerprint be a seed.
3. **Votes**.  The *head* of a seed's posting list (the ``head_length`` smallest ids
   of the documents containing it, from the index) casts one vote per document.
   With pseudo-random doc ids, the heads of every seed of a passage shared by
   several documents all point at the same few members, the ones with the smallest
   ids, so these gather several votes while coincidental sharers get one.
   A vote weighs 1 (``votes="count"``) or the rarity of its seed
   (``votes="rarity"``, :class:`RarityVotes`): sharing a fingerprint found in two
   documents is strong evidence of reuse on its own, sharing one found in
   thousands is not, and in a large corpus a seed's head is mostly coincidental
   sharers unless the seed is rare.
4. **Targets**.  The documents with votes adding up to at least ``min_votes`` and
   a smaller id than ``d``, by decreasing votes, at most ``max_targets`` of them.  Comparing only
   with smaller ids emits every edge exactly once: the member with the smallest id
   of a passage is reached by all the others and does not need to look for them.
5. **Chains**.  ``d`` is compared with each target by
   :meth:`comparators.FingerprintChainComparator.chains_of_entries`: the shared
   fingerprints are clustered in position space, and each cluster heavy enough
   for ``(min_fragment_length, min_probability)`` is a shared passage.
6. One edge per chain.

Documents are processed in batches, so that the heads of all their seeds and the
forward entries of all their targets are read in two sorted batch reads.

Distribution and output
-----------------------
The corpus is split into ranges of ``range_size`` doc ids.  Ranges are independent
and, doc ids being pseudo-random, alike in their workload, so :func:`run_clustering`
simply strides them over ``n_jobs`` jobs (e.g. a SLURM job array; the job index
defaults to ``SLURM_ARRAY_TASK_ID``) and over a process pool within a job.  All
processes memory-map the same index, sharing its pages through the page cache.

Each job appends its edges to a single raw record file, ``edges-{job}.bin``, and
logs each completed range in ``done-{job}.jsonl`` once its records are on disk.
A run can be resumed after an interruption: ranges listed in any manifest are
skipped, and :func:`read_edges` only reads the records of listed ranges.
``params.json`` records the parameters of the run.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
from numba import njit

from . import index_builder
from .comparators import DEFAULT_OFFSET_THRESHOLD, DEFAULT_POSITION_THRESHOLD, FingerprintChainComparator
from .indexes import DOC_ID_DTYPE, ForwardIndex

EDGE_DTYPE = np.dtype(
    [
        ("doc", DOC_ID_DTYPE),
        ("other", DOC_ID_DTYPE),  # other < doc
        # Character spans [start, approx_end) of the passage in each document; the
        # end is an estimate (see comparators.approximate_ends).
        ("doc_start", np.uint32),
        ("doc_approx_end", np.uint32),
        ("other_start", np.uint32),
        ("other_approx_end", np.uint32),
        ("weight", np.float32),  # chain weight (see FingerprintChainComparator)
    ]
)

PARAMS_FILE = "params.json"
EDGES_PATTERN = "edges-{job:04d}.bin"
DONE_PATTERN = "done-{job:04d}.jsonl"


@dataclass(frozen=True)
class ClusteringParams:
    """Parameters of an edge extraction run (see the module docstring).

    Attributes
    ----------
    min_fragment_length, min_probability : float
        A chain is a shared passage if its weight gives at least ``min_probability``
        for a passage of ``min_fragment_length`` characters (defaults 1000, 0.5).
    head_length : int or None
        Number of posting head entries voting per seed (default: the index's ``K``).
    votes : str
        Vote weighting: ``"count"`` (one per head entry) or ``"rarity"``
        (:class:`RarityVotes`: 1 for a seed found in two documents, decreasing to
        0 at ``max_df``).
    min_votes : float
        Total vote weight a document needs to be compared with (default 2).  With
        ``votes="rarity"`` it counts rarest-possible seeds: ``1`` lets a single
        seed shared by two documents suffice, while seeds of document frequency
        ``sqrt(2 * max_df)`` (weight 0.5) must come in pairs.
    max_df : int
        Fingerprints found in more documents are ignored (boilerplate; default 10 000).
    max_targets : int
        Comparisons per document at most (default 50).
    seeds : str
        Seed extractor: ``"window"`` (:class:`WindowMinDf`) or ``"all"``
        (:class:`AllFingerprints`).
    omega : int
        Window of the ``"window"`` extractor, in eligible fingerprints (default 10).
    rarity_weighted : bool
        Weight chains by fingerprint rarity (default False).
    position_threshold, offset_threshold, min_cluster_size : int
        Chain clustering thresholds, in characters (see
        :class:`FingerprintChainComparator`; defaults 110, 65, 5).
    batch_size : int
        Documents processed together (default 1024).
    range_size : int
        Documents per range, the unit of work and of restart (default 100 000).
    """

    min_fragment_length: float = 1000.0
    min_probability: float = 0.5
    head_length: Optional[int] = None
    votes: str = "count"
    min_votes: float = 2.0
    max_df: int = 10_000
    max_targets: int = 50
    seeds: str = "window"
    omega: int = 10
    rarity_weighted: bool = False
    position_threshold: int = DEFAULT_POSITION_THRESHOLD
    offset_threshold: int = DEFAULT_OFFSET_THRESHOLD
    min_cluster_size: int = 5
    batch_size: int = 1024
    range_size: int = 100_000

    def __post_init__(self):
        if self.seeds not in SEED_EXTRACTORS:
            raise ValueError(f"unknown seed extractor {self.seeds!r}; choose from {sorted(SEED_EXTRACTORS)}")
        if self.votes not in VOTE_WEIGHTINGS:
            raise ValueError(f"unknown vote weighting {self.votes!r}; choose from {sorted(VOTE_WEIGHTINGS)}")
        for name in ("max_df", "max_targets", "omega", "batch_size", "range_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if not self.min_votes > 0:
            raise ValueError("min_votes must be positive")
        if self.head_length is not None and self.head_length < 1:
            raise ValueError("head_length must be at least 1")
        if self.votes == "rarity" and self.max_df <= MIN_SEED_DF:
            raise ValueError(f"rarity-weighted votes need max_df > {MIN_SEED_DF}")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ClusteringParams":
        return cls(**d)

    def comparator(self, index: ForwardIndex) -> FingerprintChainComparator:
        return FingerprintChainComparator(
            index,
            rarity_weighted=self.rarity_weighted,
            position_threshold=self.position_threshold,
            offset_threshold=self.offset_threshold,
            min_cluster_size=self.min_cluster_size,
        )

    def seed_extractor(self) -> "SeedExtractor":
        return SEED_EXTRACTORS[self.seeds](self)

    def vote_weighting(self) -> "VoteWeighting":
        return VOTE_WEIGHTINGS[self.votes](self)


# ---------------------------------------------------------------------------
# Seed extractors
# ---------------------------------------------------------------------------


class SeedExtractor:
    """Chooses which fingerprints of a document cast votes.

    ``select(fp_ids, df)`` takes the fingerprint ids of a document in position order
    and their document frequencies, and returns the ids of the seeds (duplicates
    allowed; they are removed by the caller).
    """

    def __init__(self, params: ClusteringParams):
        self.max_df = params.max_df

    def eligible(self, df: np.ndarray) -> np.ndarray:
        """Mask of the fingerprints that are not boilerplate."""
        return df <= self.max_df

    def select(self, fp_ids: np.ndarray, df: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class AllFingerprints(SeedExtractor):
    """Every eligible fingerprint is a seed."""

    def select(self, fp_ids: np.ndarray, df: np.ndarray) -> np.ndarray:
        return fp_ids[self.eligible(df)]


class WindowMinDf(SeedExtractor):
    """The least common fingerprint of every window of ``omega`` consecutive
    eligible fingerprints (ties broken by the smallest id)."""

    def __init__(self, params: ClusteringParams):
        super().__init__(params)
        self.omega = params.omega

    def select(self, fp_ids: np.ndarray, df: np.ndarray) -> np.ndarray:
        keep = self.eligible(df)
        return _window_min_df(fp_ids[keep].astype(np.int64), df[keep].astype(np.int64), self.omega)


@njit(cache=True, nogil=True)
def _window_min_df(fp_ids: np.ndarray, df: np.ndarray, omega: int) -> np.ndarray:
    """Distinct minima of ``(df, fp_id)`` over each window of ``omega`` entries (one
    window if there are fewer), in order of first selection."""
    n = len(fp_ids)
    if n == 0:
        return np.empty(0, np.int64)
    width = min(omega, n)
    out = np.empty(n - width + 1, np.int64)
    count = 0
    last = -1
    for start in range(n - width + 1):
        best = start
        for i in range(start + 1, start + width):
            if df[i] < df[best] or (df[i] == df[best] and fp_ids[i] < fp_ids[best]):
                best = i
        if best != last:  # the same minimum spans consecutive windows
            out[count] = fp_ids[best]
            count += 1
            last = best
    return out[:count]


SEED_EXTRACTORS = {"window": WindowMinDf, "all": AllFingerprints}


# ---------------------------------------------------------------------------
# Vote weightings
# ---------------------------------------------------------------------------

MIN_SEED_DF = 2  # the index has dropped its singletons


class VoteWeighting:
    """Weight of the votes cast by the head of a seed, from the seed's document
    frequency: ``__call__(df)`` maps an array of frequencies to an array of weights."""

    def __init__(self, params: ClusteringParams):
        self.max_df = params.max_df

    def __call__(self, df: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class CountVotes(VoteWeighting):
    """Every vote weighs 1: a document is a target once ``min_votes`` heads point at it."""

    def __call__(self, df: np.ndarray) -> np.ndarray:
        return np.ones(len(df), dtype=np.float64)


class RarityVotes(VoteWeighting):
    r"""A vote weighs the rarity of its seed, :math:`\log(\text{max\_df} / df) /
    \log(\text{max\_df} / 2)`: 1 for a fingerprint found in two documents, 0.5 at
    :math:`\sqrt{2\,\text{max\_df}}`, 0 at the boilerplate cut-off.

    ``min_votes`` thus counts rarest-possible seeds.  One such seed pointing at a
    document is enough evidence to compare with it; in a large corpus, where the
    heads of mid-frequency seeds are filled with coincidental sharers of low ids,
    several of those must agree before a comparison is worth its cost.
    """

    def __init__(self, params: ClusteringParams):
        super().__init__(params)
        self.log_range = np.log(self.max_df / MIN_SEED_DF)

    def __call__(self, df: np.ndarray) -> np.ndarray:
        df = np.clip(np.asarray(df, dtype=np.float64), MIN_SEED_DF, self.max_df)
        return np.log(self.max_df / df) / self.log_range  # exactly 1.0 at MIN_SEED_DF


VOTE_WEIGHTINGS = {"count": CountVotes, "rarity": RarityVotes}


# ---------------------------------------------------------------------------
# Edge extraction over a doc id range
# ---------------------------------------------------------------------------


def cluster_range(
    index: ForwardIndex,
    comparator: FingerprintChainComparator,
    lo: int,
    hi: int,
    params: ClusteringParams,
) -> np.ndarray:
    """Edges of the documents with ids in ``[lo, hi)``, as an ``EDGE_DTYPE`` array
    ordered by ``doc``.  ``index`` must have dropped its singletons (``min_df >= 2``)."""
    if index.min_df < 2:
        raise ValueError(
            "the clustering needs a compact index (singletons dropped, min_df >= 2); "
            "see index_builder.finalise_index or build_index(compact_index=True)"
        )
    extractor = params.seed_extractor()
    weighting = params.vote_weighting()
    head_length = params.head_length or index.K
    if head_length > index.K:
        raise ValueError(f"head_length {head_length} exceeds the index's head length {index.K}")
    threshold = comparator.min_score(params.min_fragment_length, params.min_probability)
    chunks = []
    for start in range(lo, hi, params.batch_size):
        chunks.append(
            _cluster_batch(
                index, comparator, extractor, weighting, start, min(start + params.batch_size, hi), params, head_length, threshold
            )
        )
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=EDGE_DTYPE)


def _cluster_batch(index, comparator, extractor, weighting, lo, hi, params, head_length, threshold) -> np.ndarray:
    """:func:`cluster_range` for one batch of documents (two batched reads)."""
    docs = np.arange(lo, hi)
    entries = index.forward_batch(docs)

    # Seeds of every document (their df gathered once, in increasing order), then
    # the heads of all of them in one read.
    fps = [e["fp"] for e in entries]
    unique_fps, inverse = np.unique(np.concatenate(fps), return_inverse=True)
    unique_df = index.df[unique_fps]
    dfs = np.split(unique_df[inverse], np.cumsum([len(f) for f in fps])[:-1])
    seeds_of_doc = [np.unique(extractor.select(fp, df)) for fp, df in zip(fps, dfs)]
    seeds = np.concatenate(seeds_of_doc)
    doc_of_seed = np.repeat(np.arange(len(docs)), [len(s) for s in seeds_of_doc])
    weight_of_seed = weighting(unique_df[np.searchsorted(unique_fps, seeds.astype(unique_fps.dtype))])
    voters, owner = index.heads_flat(seeds, head_length)

    # Votes: each document of a seed's head votes for the pair (document, candidate)
    # with the seed's weight.  Per document, keep the candidates with enough votes
    # and a smaller id, by decreasing votes, at most max_targets of them.
    n = index.num_documents
    pair, pair_of_vote = np.unique(doc_of_seed[owner] * n + voters.astype(np.int64), return_inverse=True)
    votes = np.bincount(pair_of_vote, weights=weight_of_seed[owner], minlength=len(pair))
    doc_idx, candidate = np.divmod(pair, n)
    keep = (votes >= params.min_votes) & (candidate < docs[doc_idx])
    order = np.lexsort((candidate[keep], -votes[keep], doc_idx[keep]))
    doc_idx, candidate = doc_idx[keep][order], candidate[keep][order]
    top = np.arange(len(doc_idx)) - np.searchsorted(doc_idx, doc_idx) < params.max_targets
    doc_idx, targets = doc_idx[top], candidate[top]

    # Forward entries of all targets in one read, then the chains of every pair.
    unique_targets, target_idx = np.unique(targets, return_inverse=True)
    prepared_targets = [comparator.prepare(e) for e in index.forward_batch(unique_targets)]
    prepared_docs = {i: comparator.prepare(entries[i]) for i in np.unique(doc_idx).tolist()}
    edges = []
    for i, t, other in zip(doc_idx.tolist(), target_idx.tolist(), targets.tolist()):
        chains = comparator.chains_of_prepared(prepared_docs[i], prepared_targets[t], threshold)
        if len(chains):
            rows = np.empty(len(chains), dtype=EDGE_DTYPE)
            rows["doc"] = docs[i]
            rows["other"] = other
            rows["doc_start"], rows["doc_approx_end"] = chains["start1"], chains["approx_end1"]
            rows["other_start"], rows["other_approx_end"] = chains["start2"], chains["approx_end2"]
            rows["weight"] = chains["weight"]
            edges.append(rows)
    return np.concatenate(edges) if edges else np.empty(0, dtype=EDGE_DTYPE)


# ---------------------------------------------------------------------------
# Driver: ranges over jobs and processes, output files
# ---------------------------------------------------------------------------


def run_clustering(
    index_dir: str,
    out_dir: str,
    params: Optional[ClusteringParams] = None,
    n_workers: Optional[int] = None,
    job: Optional[int] = None,
    n_jobs: Optional[int] = None,
    delete_existing: bool = False,
) -> None:
    """Extract the edges of the whole corpus (or this job's share of it) into ``out_dir``.

    Args:
        index_dir: Directory of a final index (see ``index_builder.build_index``).
        out_dir: Output directory (see the module docstring for its contents).
        params: Parameters of the run (default: ``ClusteringParams()``).  A run
            resumed in an existing ``out_dir`` must use the same parameters.
        n_workers: Processes per job (default: the CPUs available to this process).
        job, n_jobs: This job's index and the number of jobs sharing the work
            (defaults: ``SLURM_ARRAY_TASK_ID`` / ``SLURM_ARRAY_TASK_COUNT`` if set,
            else a single job).  Job ``j`` handles the ranges ``r`` with
            ``r % n_jobs == j`` that no manifest lists as done.
        delete_existing: If True, an existing ``out_dir`` is emptied first.
    """
    params = params or ClusteringParams()
    n_workers, _ = index_builder._resolve_resources(n_workers, None)
    if job is None:
        job = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    if n_jobs is None:
        n_jobs = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
    if not 0 <= job < n_jobs:
        raise ValueError(f"job must lie in [0, {n_jobs})")

    if delete_existing and os.path.isdir(out_dir):
        for name in os.listdir(out_dir):
            os.remove(os.path.join(out_dir, name))
    os.makedirs(out_dir, exist_ok=True)
    params_path = os.path.join(out_dir, PARAMS_FILE)
    if os.path.isfile(params_path):
        with open(params_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing != params.to_dict():
            raise ValueError(f"{out_dir} holds a run with different parameters; pass delete_existing=True to replace it")
    else:
        with open(params_path, "w", encoding="utf-8") as f:
            json.dump(params.to_dict(), f, indent=1)

    with ForwardIndex(index_dir) as index:
        n_docs = index.num_documents
    n_ranges = -(-n_docs // params.range_size)
    done = completed_ranges(out_dir)
    ranges = [r for r in range(job, n_ranges, n_jobs) if r not in done]
    print(
        f"Job {job}/{n_jobs}: {len(ranges)} of {n_ranges} ranges of {params.range_size:,} documents "
        f"to process with {n_workers} workers ({len(done)} already done)", flush=True,
    )
    if not ranges:
        return

    edges_path = os.path.join(out_dir, EDGES_PATTERN.format(job=job))
    done_path = os.path.join(out_dir, DONE_PATTERN.format(job=job))
    tasks = [(index_dir, params.to_dict(), r * params.range_size, min((r + 1) * params.range_size, n_docs)) for r in ranges]
    with open(edges_path, "ab") as edges_file, open(done_path, "a", encoding="utf-8") as done_file:

        def record(k: int, edges: np.ndarray) -> None:
            edges_file.seek(0, os.SEEK_END)
            offset = edges_file.tell()
            edges_file.write(edges.tobytes())
            edges_file.flush()
            os.fsync(edges_file.fileno())
            done_file.write(json.dumps({"range": ranges[k], "offset": offset, "n_edges": len(edges)}) + "\n")
            done_file.flush()

        index_builder._run_pool(n_workers, _cluster_task, tasks, "ranges", on_result=record)
    print(f"Job {job}/{n_jobs} done.", flush=True)


_WORKER: Dict[str, object] = {}  # index and comparator of this worker process


def _cluster_task(task) -> np.ndarray:
    """Pool job: :func:`cluster_range` over ``[lo, hi)``, reusing the index opened
    by this process for its previous tasks."""
    index_dir, params_dict, lo, hi = task
    params = ClusteringParams.from_dict(params_dict)
    if _WORKER.get("index_dir") != index_dir:
        index = ForwardIndex(index_dir)
        _WORKER.update(index_dir=index_dir, index=index, comparator=params.comparator(index))
    return cluster_range(_WORKER["index"], _WORKER["comparator"], lo, hi, params)


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


def _manifests(out_dir: str) -> Iterator[Tuple[str, List[dict]]]:
    """``(edges file, manifest lines)`` of every job found in ``out_dir``."""
    for name in sorted(os.listdir(out_dir)):
        if name.startswith("done-") and name.endswith(".jsonl"):
            job = int(name[len("done-") : -len(".jsonl")])
            with open(os.path.join(out_dir, name), "r", encoding="utf-8") as f:
                lines = [json.loads(line) for line in f if line.strip()]
            yield os.path.join(out_dir, EDGES_PATTERN.format(job=job)), lines


def completed_ranges(out_dir: str) -> Set[int]:
    """Indices of the ranges whose edges are on disk."""
    if not os.path.isdir(out_dir):
        return set()
    return {line["range"] for _, lines in _manifests(out_dir) for line in lines}


def read_params(out_dir: str) -> ClusteringParams:
    with open(os.path.join(out_dir, PARAMS_FILE), "r", encoding="utf-8") as f:
        return ClusteringParams.from_dict(json.load(f))


def iter_edges(out_dir: str) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield ``(range index, edges)`` for every completed range, in file order."""
    for edges_path, lines in _manifests(out_dir):
        if not lines:
            continue
        with open(edges_path, "rb") as f:
            for line in lines:
                f.seek(line["offset"])
                data = f.read(line["n_edges"] * EDGE_DTYPE.itemsize)
                yield line["range"], np.frombuffer(data, dtype=EDGE_DTYPE)


def read_edges(out_dir: str) -> np.ndarray:
    """All the edges of the completed ranges, as one ``EDGE_DTYPE`` array."""
    chunks = [edges for _, edges in iter_edges(out_dir)]
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=EDGE_DTYPE)


def edges_with_names(index: ForwardIndex, edges: np.ndarray) -> List[dict]:
    """Edges as dictionaries with external document names, for inspection."""
    return [
        {
            "doc": index.doc_name(int(e["doc"])),
            "other": index.doc_name(int(e["other"])),
            "doc_span": (int(e["doc_start"]), int(e["doc_approx_end"])),
            "other_span": (int(e["other_start"]), int(e["other_approx_end"])),
            "weight": float(e["weight"]),
        }
        for e in edges
    ]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> None:
    defaults = ClusteringParams()
    parser = argparse.ArgumentParser(description="Extract text-reuse edges from a final forward index.")
    parser.add_argument("index_dir", help="Directory of the final index")
    parser.add_argument("out_dir", help="Output directory")
    parser.add_argument("--n_workers", type=int, default=None, help="Processes per job (default: available CPUs)")
    parser.add_argument("--job", type=int, default=None, help="Index of this job (default: SLURM_ARRAY_TASK_ID or 0)")
    parser.add_argument("--n_jobs", type=int, default=None, help="Number of jobs (default: SLURM_ARRAY_TASK_COUNT or 1)")
    parser.add_argument("--delete_existing", action="store_true", help="Empty an existing output directory")
    for field in dataclasses.fields(ClusteringParams):
        default = getattr(defaults, field.name)
        if isinstance(default, bool):
            parser.add_argument(f"--{field.name}", type=_parse_bool, default=default, help=f"(default: {default})")
        else:
            kind = int if default is None else type(default)
            parser.add_argument(f"--{field.name}", type=kind, default=default, help=f"(default: {default})")
    args = parser.parse_args(argv)
    params = ClusteringParams(**{f.name: getattr(args, f.name) for f in dataclasses.fields(ClusteringParams)})
    run_clustering(args.index_dir, args.out_dir, params, args.n_workers, args.job, args.n_jobs, args.delete_existing)


def _parse_bool(s: str) -> bool:
    return s.lower() in ("1", "true", "yes")


if __name__ == "__main__":
    main()
