"""Extracting text-reuse edges between the documents of a final forward index.

The goal is a *provenance graph* of the corpus: which documents share which passage.
This module produces its **edges**: for every document, one record per region it
shares with an earlier document (:data:`EDGE_DTYPE`): ``doc1`` is the earlier
document (smaller id), the *representative* of the passage, ``doc2`` the later one
that shares it, with the passage's span in both (character offsets, from the first
matched k-gram to the start of the last one, see ``comparators.CHAIN_DTYPE``) and
the chain's ``score``.  A passage shared by several documents yields a star of edges
around its member of smallest id, not a clique.  ``deja_lu.clusters.ClusteringResults``
reads a run back, with the index it was made from, groups the edges into clusters,
and can settle the exact bounds of the passages against the texts of the corpus.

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
``params.json`` records the index directory and the parameters of the run
(:func:`read_run`); ``deja_lu.clusters.ClusteringResults`` is the reader of a run.

The records of a range are ordered by ``doc2``, so the edges of a document as
``doc2`` are found in the records of its range.  Its edges as ``doc1`` (and the
clusters, which group the edges of a representative) need the edges in ``doc1``
order: :func:`sort_edges` writes that sorted copy, ``by_doc1.npy``, with a coarse
index of it, ``by_doc1_bounds.npy``, and ``by_doc1.json`` (written last), which
lists the ranges it was made from.  A single-job :func:`run_clustering` writes it
once every range is done (also when it has nothing left to process, e.g. when
resubmitted after a job array), and ``ClusteringResults`` writes it when it is
missing or out of date.

The features of the clustered documents, when they have been extracted, are in the
``doc_feats`` subdirectory of the run (see ``deja_lu.feature_extractor``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
from numba import njit

from . import index_builder
from .comparators import DEFAULT_EDIT_RATE, DEFAULT_OFFSET_THRESHOLD, DEFAULT_POSITION_THRESHOLD, FingerprintChainComparator
from .indexes import DOC_ID_DTYPE, ForwardIndex

EDGE_DTYPE = np.dtype(
    [
        ("doc1", DOC_ID_DTYPE),  # the earlier document (doc1 < doc2): the representative of the passage
        ("doc2", DOC_ID_DTYPE),  # the later document, which shares the passage
        # Character span of the passage in each document, from the first matched
        # k-gram to the start of the last one plus one (the passage certainly reaches
        # it; see comparators.CHAIN_DTYPE).  ClusteringResults settles the exact span.
        ("doc1_start", np.uint32),
        ("doc1_end", np.uint32),
        ("doc2_start", np.uint32),
        ("doc2_end", np.uint32),
        ("score", np.float32),  # chain score (see FingerprintChainComparator)
    ]
)
EDGE_FIELDS = EDGE_DTYPE.names

PARAMS_FILE = "params.json"
EDGE_FORMAT = 2  # layout of the edge records; bumped when EDGE_DTYPE changes
EDGES_PATTERN = "edges-{job:04d}.bin"
DONE_PATTERN = "done-{job:04d}.jsonl"
# The edges sorted by (doc1, doc1_start, doc2), see sort_edges.
SORTED_FILE = "by_doc1.npy"
SORTED_BOUNDS_FILE = "by_doc1_bounds.npy"
SORTED_META_FILE = "by_doc1.json"
DOC_FEATS_DIR = "doc_feats"  # the features of the clustered documents (deja_lu.feature_extractor)
DOC1_BLOCK = 1024  # doc1 ids per entry of the coarse index of the sorted edges
SORT_BYTES_PER_EDGE = 3 * EDGE_DTYPE.itemsize  # a unit of the sort, its sort keys and permutation, its sorted copy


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
    avg_chars_per_word : float or None
        Average number of characters per word of the probability model (default:
        estimated from the index; see :class:`comparators.FingerprintChainComparator`).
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
    avg_chars_per_word: Optional[float] = None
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
        if self.avg_chars_per_word is not None and self.avg_chars_per_word <= 0:
            raise ValueError("avg_chars_per_word must be positive")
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
            avg_chars_per_word=self.avg_chars_per_word,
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
    ordered by ``doc2`` (the processed document).  ``index`` must have dropped its singletons (``min_df >= 2``)."""
    return cluster_docs(index, comparator, np.arange(lo, hi), params)


def cluster_docs(
    index: ForwardIndex,
    comparator: FingerprintChainComparator,
    doc_ids: np.ndarray,
    params: ClusteringParams,
) -> np.ndarray:
    """Edges of the documents ``doc_ids`` (internal ids, any order, in batches of
    ``params.batch_size``), as an ``EDGE_DTYPE`` array ordered by ``doc2`` (the processed document).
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
            # The seeds of the passage: from its first matched k-gram to its last
            # (no fingerprint of the document, hence no seed, lies in between the
            # last matched k-gram and the document's next fingerprint).
            a = np.searchsorted(seeds["position"][s0:s1], chains["start1"])
            b = np.searchsorted(seeds["position"][s0:s1], chains["end1"])
            live_before = np.concatenate(([0], np.cumsum(live)))
            found.append((i, t, chains[live_before[b] > live_before[a]]))
            for start, end in zip(a.tolist(), b.tolist()):
                live[start:end] = False

    edges = []
    for i, target, chains in found:
        # The processed document (the later id) is doc2, its target (earlier) doc1;
        # the chains were computed with the processed document as first document.
        rows = np.empty(len(chains), dtype=EDGE_DTYPE)
        rows["doc1"] = target
        rows["doc2"] = docs[i]
        for side, which in (("doc2", "1"), ("doc1", "2")):
            for bound in ("start", "end"):
                rows[f"{side}_{bound}"] = chains[f"{bound}{which}"]
        rows["score"] = chains["score"]
        edges.append(rows)
    if not edges:
        return np.empty(0, dtype=EDGE_DTYPE)
    out = np.concatenate(edges)
    return out[np.lexsort((out["doc1"], out["doc2_start"], out["doc2"]))]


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
        if os.path.isdir(os.path.join(out_dir, DOC_FEATS_DIR)):
            shutil.rmtree(os.path.join(out_dir, DOC_FEATS_DIR))  # made from the edges removed here
        for name in os.listdir(out_dir):
            os.remove(os.path.join(out_dir, name))
    os.makedirs(out_dir, exist_ok=True)
    index_dir = os.path.abspath(index_dir)
    params_path = os.path.join(out_dir, PARAMS_FILE)
    if os.path.isfile(params_path):
        existing_index, existing = read_run(out_dir)
        if existing != params:
            raise ValueError(f"{out_dir} holds a run with different parameters; pass delete_existing=True to replace it")
        if os.path.realpath(existing_index) != os.path.realpath(index_dir):
            raise ValueError(f"{out_dir} holds a run over another index ({existing_index}); pass delete_existing=True to replace it")
    else:
        with open(params_path, "w", encoding="utf-8") as f:
            json.dump({"index_dir": index_dir, "params": params.to_dict(), "edge_format": EDGE_FORMAT}, f, indent=1)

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
        _sort_when_complete(out_dir, n_ranges, n_jobs, n_workers)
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
    _sort_when_complete(out_dir, n_ranges, n_jobs, n_workers)


def _sort_when_complete(out_dir: str, n_ranges: int, n_jobs: int, n_workers: int) -> None:
    """Write the sorted copy of the edges (:func:`sort_edges`) if this is a
    single-job run, every range is done and the copy is missing or out of date.
    (Within a job array, the jobs cannot tell which of them finishes last.)"""
    if n_jobs == 1 and completed_ranges(out_dir) >= set(range(n_ranges)) and not sorted_up_to_date(out_dir):
        print(f"Sorting the edges of {out_dir} by representative.", flush=True)
        sort_edges(out_dir, n_workers)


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


def read_run(out_dir: str) -> Tuple[str, ClusteringParams]:
    """``(index directory, parameters)`` of a run, from its ``params.json``."""
    path = os.path.join(out_dir, PARAMS_FILE)
    with open(path, "r", encoding="utf-8") as f:
        recorded = json.load(f)
    if not isinstance(recorded, dict) or "params" not in recorded or "index_dir" not in recorded:
        raise ValueError(
            f"{path} has the layout of an older run (parameters only, no index directory): "
            "rerun the clustering to read it with ClusteringResults"
        )
    if recorded.get("edge_format") != EDGE_FORMAT:
        raise ValueError(
            f"{path} belongs to an older run whose edge records have another layout "
            f"(format {recorded.get('edge_format', 1)}, expected {EDGE_FORMAT}): rerun the clustering"
        )
    return recorded["index_dir"], ClusteringParams.from_dict(recorded["params"])


def read_params(out_dir: str) -> ClusteringParams:
    """The parameters of a run."""
    return read_run(out_dir)[1]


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
    """All the edges of the completed ranges, as one ``EDGE_DTYPE`` array (in
    memory: for a large run, see ``deja_lu.clusters.ClusteringResults``)."""
    chunks = [edges for _, edges in iter_edges(out_dir)]
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=EDGE_DTYPE)


def _chunks(out_dir: str) -> List[Tuple[int, str, int, int]]:
    """``(range, edges file, byte offset, number of edges)`` of every completed
    range, in range order."""
    return sorted((line["range"], path, line["offset"], line["n_edges"]) for path, lines in _manifests(out_dir) for line in lines)


class _EdgeFiles:
    """Read-only views on the records of edge files, through one memory map per file.

    The map is of bytes: after a job killed mid-write and resumed, the records of
    the next ranges no longer start at a multiple of the record size."""

    def __init__(self):
        self._maps: Dict[str, np.ndarray] = {}

    def view(self, path: str, offset: int, n_edges: int) -> np.ndarray:
        if n_edges == 0:
            return np.empty(0, dtype=EDGE_DTYPE)
        end = offset + n_edges * EDGE_DTYPE.itemsize
        raw = self._maps.get(path)
        if raw is None or len(raw) < end:  # not mapped yet, or mapped before the file grew
            raw = self._maps[path] = np.asarray(np.memmap(path, dtype=np.uint8, mode="r"))
        return raw[offset:end].view(EDGE_DTYPE)


# ---------------------------------------------------------------------------
# The edges sorted by representative
# ---------------------------------------------------------------------------


def sort_edges(
    out_dir: str,
    n_workers: Optional[int] = None,
    max_memory_gb: Optional[float] = None,
    block_size: int = DOC1_BLOCK,
) -> None:
    """Write the edges of the completed ranges of a run sorted by ``(doc1,
    doc1_start, doc2)``, the order of the clusters, into ``out_dir``:

    - ``by_doc1.npy``: the sorted ``EDGE_DTYPE`` records;
    - ``by_doc1_bounds.npy``: the rows of the representatives with ids in
      ``[b * block_size, (b + 1) * block_size)`` are ``[bounds[b], bounds[b + 1])``;
    - ``by_doc1.json`` (written last): the ranges the copy was made from (see
      :func:`sorted_up_to_date`), the number of edges and ``block_size``.

    The sort is external: the edges are counted per block of representatives, the
    blocks grouped into *units* of at most ``max_memory_gb / n_workers`` worth of
    edges, the edges of every range scattered into the place of their unit, then
    every unit sorted in memory.  Defaults: the CPUs available to this process and
    80% of the available memory.  Any earlier copy is replaced.
    """
    n_workers, max_memory_gb = index_builder._resolve_resources(n_workers, max_memory_gb)
    if block_size < 1:
        raise ValueError("block_size must be at least 1")
    chunks = _chunks(out_dir)
    sources = [(path, offset, n) for _, path, offset, n in chunks if n]
    paths = {name: os.path.join(out_dir, name) for name in (SORTED_FILE, SORTED_BOUNDS_FILE, SORTED_META_FILE)}
    if os.path.exists(paths[SORTED_META_FILE]):  # the copy being replaced is no longer valid
        os.remove(paths[SORTED_META_FILE])
    tmp = {name: f"{path}.{os.getpid()}.tmp" for name, path in paths.items()}
    try:
        # 1. Edges per block of representatives.
        counts = np.zeros(0, dtype=np.int64)

        def add(_: int, block_counts: np.ndarray) -> None:
            nonlocal counts
            if len(block_counts) > len(counts):
                counts = np.concatenate([counts, np.zeros(len(block_counts) - len(counts), dtype=np.int64)])
            counts[: len(block_counts)] += block_counts

        if sources:
            tasks = [(*source, block_size) for source in sources]
            index_builder._run_pool(n_workers, _sort_count_blocks, tasks, "block counts", on_result=add)
        bounds = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        n_edges = int(bounds[-1])

        # 2. Units: runs of blocks, sorted in memory one at a time by every worker.
        max_rows = max(1, int(max_memory_gb * 2**30 / n_workers / SORT_BYTES_PER_EDGE))
        unit_blocks = _sort_units(counts, max_rows)
        unit_rows = bounds[unit_blocks]
        n_units = len(unit_blocks) - 1

        # 3. Edges per (range, unit): where every range writes in every unit.
        if sources:
            tasks = [(*source, block_size, unit_blocks) for source in sources]
            per_range = np.array(index_builder._run_pool(n_workers, _sort_count_units, tasks, "unit counts"), dtype=np.int64)
        else:
            per_range = np.zeros((0, n_units), dtype=np.int64)
        offsets = unit_rows[:-1] + np.cumsum(per_range, axis=0) - per_range

        # 4. Scatter the edges into their units, 5. sort every unit.
        if n_edges:
            out = np.lib.format.open_memmap(tmp[SORTED_FILE], mode="w+", dtype=EDGE_DTYPE, shape=(n_edges,))
            del out
            tasks = [(*source, block_size, unit_blocks, tmp[SORTED_FILE], offsets[k]) for k, source in enumerate(sources)]
            index_builder._run_pool(n_workers, _sort_scatter, tasks, "scatters")
            tasks = [(tmp[SORTED_FILE], int(lo), int(hi)) for lo, hi in zip(unit_rows[:-1], unit_rows[1:]) if hi > lo]
            index_builder._run_pool(n_workers, _sort_unit, tasks, "unit sorts")
        else:
            with open(tmp[SORTED_FILE], "wb") as f:
                np.save(f, np.empty(0, dtype=EDGE_DTYPE))

        with open(tmp[SORTED_BOUNDS_FILE], "wb") as f:
            np.save(f, bounds)
        meta = {"edge_format": EDGE_FORMAT, "block_size": block_size, "n_edges": n_edges, "ranges": [[r, n] for r, _, _, n in chunks]}
        with open(tmp[SORTED_META_FILE], "w", encoding="utf-8") as f:
            json.dump(meta, f)
        for name in (SORTED_FILE, SORTED_BOUNDS_FILE, SORTED_META_FILE):  # the metadata last
            os.replace(tmp[name], paths[name])
    finally:
        for path in tmp.values():
            if os.path.exists(path):
                os.remove(path)


def _read_sorted_meta(out_dir: str) -> Optional[dict]:
    """The ``by_doc1.json`` of a run, or None if there is none."""
    path = os.path.join(out_dir, SORTED_META_FILE)
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _is_current(meta: Optional[dict], chunks: List[Tuple[int, str, int, int]]) -> bool:
    """Whether a sorted copy (its metadata) holds the edges of exactly these ranges."""
    return meta is not None and meta.get("edge_format") == EDGE_FORMAT and meta["ranges"] == [[r, n] for r, _, _, n in chunks]


def sorted_up_to_date(out_dir: str) -> bool:
    """Whether the sorted copy of the edges (:func:`sort_edges`) exists and holds
    the edges of exactly the ranges completed now."""
    return _is_current(_read_sorted_meta(out_dir), _chunks(out_dir))


def _sort_units(counts: np.ndarray, max_rows: int) -> np.ndarray:
    """The first block of every unit, then the number of blocks: consecutive blocks
    of at most ``max_rows`` edges in all (a heavier block makes a unit alone)."""
    starts, rows = [0], 0
    for b, c in enumerate(counts.tolist()):
        if rows and rows + c > max_rows:
            starts.append(b)
            rows = 0
        rows += c
    starts.append(len(counts))
    return np.array(starts, dtype=np.int64)


def _unit_of(edges: np.ndarray, block_size: int, unit_blocks: np.ndarray) -> np.ndarray:
    return np.searchsorted(unit_blocks, edges["doc1"].astype(np.int64) // block_size, side="right") - 1


_SORT_FILES = _EdgeFiles()  # the edge files mapped by this worker process


def _sort_count_blocks(task) -> np.ndarray:
    """Pool job: the edges of a range per block of representatives."""
    path, offset, n_edges, block_size = task
    return np.bincount(_SORT_FILES.view(path, offset, n_edges)["doc1"].astype(np.int64) // block_size)


def _sort_count_units(task) -> np.ndarray:
    """Pool job: the edges of a range per unit."""
    path, offset, n_edges, block_size, unit_blocks = task
    units = _unit_of(_SORT_FILES.view(path, offset, n_edges), block_size, unit_blocks)
    return np.bincount(units, minlength=len(unit_blocks) - 1)


def _sort_scatter(task) -> None:
    """Pool job: write the edges of a range into their units, at the offsets of the range."""
    path, offset, n_edges, block_size, unit_blocks, sorted_path, offsets = task
    edges = _SORT_FILES.view(path, offset, n_edges)
    units = _unit_of(edges, block_size, unit_blocks)
    order = np.argsort(units, kind="stable")
    counts = np.bincount(units, minlength=len(unit_blocks) - 1)
    out = np.lib.format.open_memmap(sorted_path, mode="r+")
    start = 0
    for u in np.flatnonzero(counts).tolist():
        n = int(counts[u])
        out[offsets[u] : offsets[u] + n] = edges[order[start : start + n]]
        start += n
    out.flush()


def _sort_unit(task) -> None:
    """Pool job: sort the rows ``[lo, hi)`` (a unit) by ``(doc1, doc1_start, doc2)``."""
    sorted_path, lo, hi = task
    out = np.lib.format.open_memmap(sorted_path, mode="r+")
    unit = np.array(out[lo:hi])
    out[lo:hi] = unit[np.lexsort((unit["doc2"], unit["doc1_start"], unit["doc1"]))]
    out.flush()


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
