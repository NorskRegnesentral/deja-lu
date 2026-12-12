"""Extracting text-reuse edges between the documents of a final forward index.

The goal is a *provenance graph* of the corpus: which documents share which passage.
This module produces its **edges**: for every document ``d``, one record per region
of ``d`` shared with an earlier document ``e``, with the passage's span in both
documents (:data:`EDGE_DTYPE`; character offsets, the end being bracketed by a
strict and a loose bound, see ``comparators.CHAIN_DTYPE``).  A passage shared by several documents yields a
star of edges around its member of smallest id, not a clique.  Grouping edges into
clusters is a later step.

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
   fingerprint be a seed.  A seed is an occurrence: it keeps its position.
3. **Votes**.  The *head* of a seed's posting list (the ``head_length`` smallest ids
   of the documents containing it, from the index) casts one vote per document
   with a smaller id than ``d``.
   With pseudo-random doc ids, the heads of every seed of a passage shared by
   several documents all point at the same few members, the ones with the smallest
   ids, so these gather several votes while coincidental sharers get one.
   A vote weighs 1 (``votes="count"``) or the rarity of its seed
   (``votes="rarity"``, :class:`RarityVotes`): sharing a fingerprint found in two
   documents is strong evidence of reuse on its own, sharing one found in
   thousands is not, and in a large corpus a seed's head is mostly coincidental
   sharers unless the seed is rare.
   Votes are *local*: the score of a candidate is the largest total of votes cast
   by seeds lying within ``min_fragment_length`` characters of each other
   (:func:`_local_scores`), as the seeds of a shared passage are, while those of a
   merely similar document are scattered.
4. **Targets, one region at a time**.  A candidate *qualifies* when it scores at
   least ``min_votes``.  ``d`` is compared with its smallest qualifying candidate
   (:meth:`comparators.FingerprintChainComparator.chains_of_entries`: the shared
   fingerprints are clustered in position space, and each cluster heavy enough
   for ``(min_fragment_length, min_probability)`` is a shared passage, a *chain*);
   the seeds of ``d`` inside the chains found *die* and stop voting, and ``d``
   is compared with its smallest qualifying candidate again, until none is left
   or ``max_targets`` comparisons have been made.  Comparing only with smaller
   ids, smallest first, links every shared region of ``d`` to the *hub* of its
   passage, the member with the smallest id, which all the others reach: the
   edges of a passage form a star.  The other members, whose votes came from the
   same seeds, are no longer candidates once the hub has been found, and a
   passage nested in a larger one (a quote inside a copied article) keeps its
   own edge, as its hub comes first and the larger chain still holds live seeds
   outside it.  A failed comparison kills nothing.
5. One edge per chain holding a live seed (a chain whose seeds have all died has
   already been reported, with the hub, from a candidate of smaller id).

Documents are processed in batches, so that the heads of all their seeds are read
in one sorted batch read, and the forward entries of their targets in one such
read per round.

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
from .comparators import DEFAULT_EDIT_RATE, DEFAULT_OFFSET_THRESHOLD, DEFAULT_POSITION_THRESHOLD, FingerprintChainComparator
from .indexes import DOC_ID_DTYPE, ForwardIndex

EDGE_DTYPE = np.dtype(
    [
        ("doc", DOC_ID_DTYPE),
        ("other", DOC_ID_DTYPE),  # other < doc
        # Character span of the passage in each document: it starts at ``start``
        # and ends between ``strict_end`` (the passage certainly reaches it) and
        # ``loose_end`` (it does not reach it); see comparators.CHAIN_DTYPE.
        ("doc_start", np.uint32),
        ("doc_strict_end", np.uint32),
        ("doc_loose_end", np.uint32),
        ("other_start", np.uint32),
        ("other_strict_end", np.uint32),
        ("other_loose_end", np.uint32),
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
        ``min_fragment_length`` is also the span within which votes add up.
    edit_rate : float
        Tolerated word-edit rate of the probability model (default 0.05; see
        :class:`comparators.FingerprintChainComparator`).  With
        ``min_fragment_length`` and ``min_probability`` it sets the chain weight
        threshold.
    head_length : int or None
        Number of posting head entries voting per seed (default: the index's ``K``).
    votes : str
        Vote weighting: ``"count"`` (one per head entry) or ``"rarity"``
        (:class:`RarityVotes`: 1 for a seed found in two documents, decreasing to
        0 at ``max_df``).
    min_votes : float
        Vote weight, from seeds within ``min_fragment_length`` characters of each
        other, a document needs to be compared with (default 2).  With
        ``votes="rarity"`` it counts rarest-possible seeds: ``1`` lets a single
        seed shared by two documents suffice, while seeds of document frequency
        ``sqrt(2 * max_df)`` (weight 0.5) must come in pairs.
    max_df : int
        Fingerprints found in more documents are ignored (boilerplate; default 10 000).
    max_targets : int
        Comparisons per document at most (default 50); a region found with one
        candidate is not looked for in the others, so most documents need few.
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
    edit_rate: float = DEFAULT_EDIT_RATE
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
        if not 0.0 <= self.edit_rate < 1.0:
            raise ValueError("edit_rate must lie in [0, 1)")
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
            edit_rate=self.edit_rate,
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
    """Chooses which fingerprint occurrences of a document cast votes.

    ``select(fp_ids, df)`` takes the fingerprint ids of a document in position order
    and their document frequencies, and returns the increasing indices of the seeds
    in these arrays (a seed is an occurrence, with its position).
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
        return np.flatnonzero(self.eligible(df))


class WindowMinDf(SeedExtractor):
    """The least common fingerprint of every window of ``omega`` consecutive
    eligible fingerprints (ties broken by the smallest id)."""

    def __init__(self, params: ClusteringParams):
        super().__init__(params)
        self.omega = params.omega

    def select(self, fp_ids: np.ndarray, df: np.ndarray) -> np.ndarray:
        keep = np.flatnonzero(self.eligible(df))
        return keep[_window_min_df(fp_ids[keep].astype(np.int64), df[keep].astype(np.int64), self.omega)]


@njit(cache=True, nogil=True)
def _window_min_df(fp_ids: np.ndarray, df: np.ndarray, omega: int) -> np.ndarray:
    """Indices of the distinct minima of ``(df, fp_id)`` over each window of ``omega``
    entries (one window if there are fewer), in increasing order."""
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
            out[count] = best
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


@njit(cache=True, nogil=True)
def _local_scores(group: np.ndarray, position: np.ndarray, weight: np.ndarray, span: float, n_groups: int) -> np.ndarray:
    """Local vote score of every group: the largest sum of weights over the votes of
    the group lying within ``span`` characters of each other.  ``group`` must be
    non-decreasing and ``position`` increasing within each group; groups without
    votes score 0."""
    out = np.zeros(n_groups)
    j = 0
    acc = 0.0
    for i in range(len(group)):
        if i > 0 and group[i] != group[i - 1]:
            j = i
            acc = 0.0
        acc += weight[i]
        while position[i] - position[j] > span:
            acc -= weight[j]
            j += 1
        if acc > out[group[i]]:
            out[group[i]] = acc
    return out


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
    return cluster_docs(index, comparator, np.arange(lo, hi), params)


def cluster_docs(
    index: ForwardIndex,
    comparator: FingerprintChainComparator,
    doc_ids: np.ndarray,
    params: ClusteringParams,
) -> np.ndarray:
    """Edges of the documents ``doc_ids`` (internal ids, any order, in batches of
    ``params.batch_size``), as an ``EDGE_DTYPE`` array ordered by ``doc``.
    ``index`` must have dropped its singletons (``min_df >= 2``)."""
    extractor, weighting, head_length = _check_run(index, params)
    threshold = comparator.min_score(params.min_fragment_length, params.min_probability)
    doc_ids = np.unique(np.asarray(doc_ids, dtype=np.int64))
    chunks = []
    for start in range(0, len(doc_ids), params.batch_size):
        chunks.append(
            _cluster_batch(
                index, comparator, extractor, weighting, doc_ids[start : start + params.batch_size], params, head_length, threshold
            )
        )
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=EDGE_DTYPE)


def _check_run(index: ForwardIndex, params: ClusteringParams):
    """The seed extractor, vote weighting and head length of a run, after checking
    that the index suits it."""
    if index.min_df < 2:
        raise ValueError(
            "the clustering needs a compact index (singletons dropped, min_df >= 2); "
            "see index_builder.finalise_index or build_index(compact_index=True)"
        )
    head_length = params.head_length or index.K
    if head_length > index.K:
        raise ValueError(f"head_length {head_length} exceeds the index's head length {index.K}")
    return params.seed_extractor(), params.vote_weighting(), head_length


VOTES_DTYPE = np.dtype([("doc", DOC_ID_DTYPE), ("candidate", DOC_ID_DTYPE), ("votes", np.float64)])


def candidate_votes(index: ForwardIndex, doc_ids: np.ndarray, params: ClusteringParams) -> np.ndarray:
    """The candidates of the documents ``doc_ids`` before any comparison: every
    ``(doc, candidate)`` pair that received a vote, with its local vote score (step
    3 of the module docstring, all seeds alive), as a ``VOTES_DTYPE`` array.  A
    candidate qualifies when ``votes >= params.min_votes``.  For diagnostics: it
    tells whether a document missed by the clustering was never a candidate or was
    compared and rejected."""
    extractor, weighting, head_length = _check_run(index, params)
    doc_ids = np.unique(np.asarray(doc_ids, dtype=np.int64))
    chunks = []
    for start in range(0, len(doc_ids), params.batch_size):
        docs = doc_ids[start : start + params.batch_size]
        entries = index.forward_batch(docs)
        _, _, owner, voters, position, weight, doc_of_seed = _votes(index, extractor, weighting, docs, entries, head_length)
        pair, pair_of_vote = np.unique(doc_of_seed[owner] * index.num_documents + voters, return_inverse=True)
        scores = _local_scores(pair_of_vote, position, weight, params.min_fragment_length, len(pair))
        out = np.empty(len(pair), dtype=VOTES_DTYPE)
        out["doc"], out["candidate"] = np.divmod(pair, index.num_documents)
        out["doc"] = docs[out["doc"]]
        out["votes"] = scores
        chunks.append(out)
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=VOTES_DTYPE)


def _votes(index, extractor, weighting, docs, entries, head_length):
    """Seeds of the documents ``docs`` (forward entries ``entries``) and the votes
    they receive: ``(seeds, seed_bounds, owner, voters, position, weight,
    doc_of_seed)`` where the seeds of document ``i`` are
    ``seeds[seed_bounds[i]:seed_bounds[i + 1]]`` and vote ``v`` is cast by seed
    ``owner[v]`` (at ``position[v]``, weighing ``weight[v]``) for candidate
    ``voters[v]``; votes are sorted by (document, candidate, position)."""
    # Seeds of every document, with their positions (df gathered once, in increasing order).
    fps = [e["fp"] for e in entries]
    unique_fps, inverse = np.unique(np.concatenate(fps), return_inverse=True)
    dfs = np.split(index.df[unique_fps][inverse], np.cumsum([len(f) for f in fps])[:-1])
    picks = [extractor.select(fp, df) for fp, df in zip(fps, dfs)]
    seeds = np.concatenate([e[p] for e, p in zip(entries, picks)])
    seed_bounds = np.cumsum([0] + [len(p) for p in picks])  # seeds of document i: [bounds[i], bounds[i + 1])
    doc_of_seed = np.repeat(np.arange(len(docs)), np.diff(seed_bounds))
    weight_of_seed = weighting(np.concatenate([df[p] for df, p in zip(dfs, picks)]))

    # Votes: each document of a seed's head with a smaller id than the seed's
    # document, sorted by (document, candidate, position) so that the votes of a pair
    # are a run in position order.
    voters, owner = index.heads_flat(seeds["fp"], head_length)
    keep = voters < docs[doc_of_seed[owner]]
    owner, voters = owner[keep], voters[keep].astype(np.int64)
    position = seeds["position"][owner].astype(np.int64)
    order = np.lexsort((position, voters, doc_of_seed[owner]))
    owner, voters, position = owner[order], voters[order], position[order]
    return seeds, seed_bounds, owner, voters, position, weight_of_seed[owner], doc_of_seed


def _cluster_batch(index, comparator, extractor, weighting, docs, params, head_length, threshold) -> np.ndarray:
    """:func:`cluster_docs` for one batch of documents (one batched read of the
    forward entries and of the heads, then one batched read of targets per round)."""
    n = index.num_documents
    entries = index.forward_batch(docs)
    seeds, seed_bounds, owner, voters, position, weight, doc_of_seed = _votes(
        index, extractor, weighting, docs, entries, head_length
    )
    pair, pair_of_vote = np.unique(doc_of_seed[owner] * n + voters, return_inverse=True)
    doc_of_pair, candidate_of_pair = np.divmod(pair, n)

    # Rounds: every document is compared with its smallest untried candidate whose
    # live votes add up locally to min_votes; the seeds inside the chains found die,
    # so the other members of a passage already linked to its hub stop being
    # candidates.  A chain is emitted only if it holds a live seed.
    live_seed = np.ones(len(seeds), dtype=bool)
    tried = np.zeros(len(pair), dtype=bool)
    tries = np.zeros(len(docs), dtype=np.int64)
    prepared_docs, prepared_targets = {}, {}
    found = []
    while True:
        alive = np.flatnonzero(live_seed[owner] & ~tried[pair_of_vote])
        scores = _local_scores(pair_of_vote[alive], position[alive], weight[alive], params.min_fragment_length, len(pair))
        qualified = np.flatnonzero(scores >= params.min_votes)
        chosen = qualified[np.unique(doc_of_pair[qualified], return_index=True)[1]]
        chosen = chosen[tries[doc_of_pair[chosen]] < params.max_targets]
        if not len(chosen):
            break
        tried[chosen] = True
        tries[doc_of_pair[chosen]] += 1

        targets = candidate_of_pair[chosen]
        missing = [t for t in np.unique(targets).tolist() if t not in prepared_targets]
        for t, e in zip(missing, index.forward_batch(missing)):
            prepared_targets[t] = comparator.prepare(e)
        for i, t in zip(doc_of_pair[chosen].tolist(), targets.tolist()):
            if i not in prepared_docs:
                prepared_docs[i] = comparator.prepare(entries[i])
            chains = comparator.chains_of_prepared(prepared_docs[i], prepared_targets[t], threshold)
            if not len(chains):
                continue
            s0, s1 = seed_bounds[i], seed_bounds[i + 1]
            live = live_seed[s0:s1]
            # The seeds of the passage: from its first matched k-gram up to, but
            # excluding, the next fingerprint of the document (its loose end).
            a = np.searchsorted(seeds["position"][s0:s1], chains["start1"])
            b = np.searchsorted(seeds["position"][s0:s1], chains["loose_end1"])
            live_before = np.concatenate(([0], np.cumsum(live)))
            found.append((i, t, chains[live_before[b] > live_before[a]]))
            for start, end in zip(a.tolist(), b.tolist()):
                live[start:end] = False

    edges = []
    for i, other, chains in found:
        rows = np.empty(len(chains), dtype=EDGE_DTYPE)
        rows["doc"] = docs[i]
        rows["other"] = other
        for side, which in (("doc", "1"), ("other", "2")):
            for bound in ("start", "strict_end", "loose_end"):
                rows[f"{side}_{bound}"] = chains[f"{bound}{which}"]
        rows["weight"] = chains["weight"]
        edges.append(rows)
    if not edges:
        return np.empty(0, dtype=EDGE_DTYPE)
    out = np.concatenate(edges)
    return out[np.lexsort((out["other"], out["doc_start"], out["doc"]))]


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
    """Edges as dictionaries with external document names, for inspection: the
    spans are ``(start, strict_end)`` and the loose ends come separately."""
    return [
        {
            "doc": index.doc_name(int(e["doc"])),
            "other": index.doc_name(int(e["other"])),
            "doc_span": (int(e["doc_start"]), int(e["doc_strict_end"])),
            "doc_loose_end": int(e["doc_loose_end"]),
            "other_span": (int(e["other_start"]), int(e["other_strict_end"])),
            "other_loose_end": int(e["other_loose_end"]),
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
