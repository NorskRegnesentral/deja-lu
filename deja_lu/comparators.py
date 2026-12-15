"""Pairwise text-reuse comparators over a forward index.

Where FindMyText's detectors score a *query text* against an inverted index (winnow
the query, fetch posting lists, score the candidates), the comparators here score
**two documents that are both in the corpus**.  The forward index already holds the
winnowed ``(fingerprint, position)`` entries of every document, so there is no
runtime winnowing and no retrieval: a comparison is a merge-join of two
fingerprint-sorted entry lists followed by a scoring kernel, all in numba.

Two comparators share the same interface and the same probability model:

- :class:`NbSharedFingerprintsComparator` scores by the number of distinct
  fingerprints the two documents share, optionally weighted by rarity.
- :class:`FingerprintChainComparator` scores by the weight of the *largest spatial
  cluster* of shared fingerprints, clustered in the 2-D ``(position_in_doc1,
  position_offset)`` space with the rectangle method (a gap threshold, measured in
  whichever document has the smaller gap, and an offset threshold), so that
  scattered coincidental matches do not add up to a passage.

Positions are character offsets (see ``indexes.py``): the thresholds of the chain
comparator and the spans it reports are in characters.

Both expose ``compare(name1, name2, min_fragment_length)`` (external document
names) and ``_compare(doc_id1, doc_id2, min_fragment_length)`` (internal ids),
returning the probability that the two documents share a passage of at least
``min_fragment_length`` characters, plus ``compare_many`` for one document against
several.  :class:`FingerprintChainComparator` also exposes ``chains`` /
``chains_many``, which return every passage found (its weight and its span in both
documents) rather than a single probability.  Under the hood, the comparison step
(:func:`shared_fingerprints`, :func:`shared_pairs`) is independent from the
clustering step (:func:`cluster_rectangle`, :func:`cluster_summaries`); these numba
kernels are plain functions on NumPy arrays and sit at the end of the module.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from numba import njit
from scipy.special import ndtr, ndtri

from . import utils
from .indexes import ForwardIndex

# Average number of characters per word (including trailing space) for typical
# English text, used when the index cannot estimate it from its own texts (see
# ForwardIndex.get_avg_chars_per_word).  This is the size of one k-gram sliding
# step and is used to convert a fragment length in characters to an expected
# fingerprint count.
_AVG_CHARS_PER_WORD: float = 5.5

# Default clustering thresholds of FingerprintChainComparator, in characters: a
# gap of about 35 words between consecutive matches (measured in the document
# without an insertion, see cluster_rectangle) is bridged, and a local insertion
# or deletion of about 12 words, in either document, keeps the alignment.
DEFAULT_POSITION_THRESHOLD = 200
DEFAULT_OFFSET_THRESHOLD = 70

# A document ready for comparison: its fingerprint ids and their positions, both
# ordered by fingerprint id.
Prepared = Tuple[np.ndarray, np.ndarray]

# One passage found by FingerprintChainComparator.chains: its score, its number of
# distinct fingerprints and its span in each document, in characters.  A span runs
# from the first character of the first matched k-gram (``start``) to the start of
# the last matched k-gram, plus one (``end``, exclusive): the passage certainly
# reaches it, but the index, which stores where k-grams start but not where they
# end, cannot tell how far beyond.  The exact span is settled against the two
# texts by :func:`settle_chains` (``utils.exact_bounds``).
CHAIN_DTYPE = np.dtype(
    [
        ("score", np.float32),
        ("n_fingerprints", np.uint32),
        ("start1", np.uint32),
        ("end1", np.uint32),
        ("start2", np.uint32),
        ("end2", np.uint32),
    ]
)

# Tolerated word-edit rate of the probability model (see
# _BaseComparator._to_probability): the fraction of the words of a reused passage
# that may have been edited for the passage to still count as reuse.  Every edited
# word, however small the edit (a hyphen, a quote), changes k k-grams, so passages
# that look lightly edited at the character level lose fingerprints fast: raise the
# rate to detect passages with more than a few such edits.
DEFAULT_EDIT_RATE = 0.05

# ---------------------------------------------------------------------------
# Comparators
# ---------------------------------------------------------------------------


class _BaseComparator(ABC):
    r"""Shared initialisation and probability model of the comparators.

    Parameters
    ----------
    index : str or ForwardIndex
        An opened forward index, or the path of its directory (opened
        with the default settings; open it yourself to set ``df_in_memory``).
    rarity_weighted : bool
        If ``True``, score by an IDF-weighted fingerprint sum rather than a raw
        count (default: ``False``; see :class:`RarityWeighting`).
    dispersion : float
        Ratio of the variance to the mean of the shared-fingerprint count, used to
        convert raw scores to probabilities (default: 0.5; see
        :meth:`_to_probability`).
    edit_rate : float
        Tolerated word-edit rate :math:`\epsilon` of the probability model: the
        fraction of the words of a passage that may have been edited for it to
        still count as reuse (default: :data:`DEFAULT_EDIT_RATE`, 0.05; see
        :meth:`_to_probability`).
    avg_chars_per_word : float or None
        Average number of characters per word :math:`\bar{c}` of the probability
        model (default: estimated from the indexed texts by
        ``ForwardIndex.get_avg_chars_per_word``, or 5.5 with a warning if the index
        cannot read them back).

    """

    def __init__(
        self,
        index: Union[str, ForwardIndex],
        rarity_weighted: bool = False,
        dispersion: float = 0.5,
        edit_rate: float = DEFAULT_EDIT_RATE,
        avg_chars_per_word: Optional[float] = None,
    ):
        if dispersion <= 0:
            raise ValueError("dispersion must be positive")
        if not 0.0 <= edit_rate < 1.0:
            raise ValueError("edit_rate must lie in [0, 1)")
        if avg_chars_per_word is not None and avg_chars_per_word <= 0:
            raise ValueError("avg_chars_per_word must be positive")
        self._owns_index = not isinstance(index, ForwardIndex)
        self.index = ForwardIndex(index) if self._owns_index else index
        self.rarity_weighted = rarity_weighted
        self.dispersion = dispersion
        self.edit_rate = edit_rate
        self.avg_chars_per_word = (
            self._estimate_avg_chars_per_word() if avg_chars_per_word is None else avg_chars_per_word
        )
        self.index_metadata = self.index.get_metadata()
        # Rarity weights are calibrated once from the index so that scores stay on
        # the scale of a plain count (see RarityWeighting); summing unequal weights
        # widens the score distribution, which the dispersion accounts for.
        self.weighting = RarityWeighting(self.index) if rarity_weighted else None
        self._score_dispersion = dispersion + (
            self.weighting.extra_dispersion if self.weighting else 0.0
        )

    def _estimate_avg_chars_per_word(self) -> float:
        try:
            return self.index.get_avg_chars_per_word()
        except (ValueError, OSError) as e:
            warnings.warn(
                f"Cannot estimate the average number of characters per word of {self.index.index_dir} "
                f"({e}): using {_AVG_CHARS_PER_WORD}",
                stacklevel=3,
            )
            return _AVG_CHARS_PER_WORD

    # ------------------------------------------------------------------ public

    def compare(self, name1: str, name2: str, min_fragment_length: float = 1000.0) -> float:
        """Probability that documents ``name1`` and ``name2`` (external names) share
        a passage of at least ``min_fragment_length`` characters (default 1 000).

        Raises ``KeyError`` if a name is not in the index.
        """
        return self._compare(self.index.doc_id(name1), self.index.doc_id(name2), min_fragment_length)

    def compare_many(
        self, name: str, names: Sequence[str], min_fragment_length: float = 1000.0
    ) -> np.ndarray:
        """:meth:`compare` of ``name`` against each of ``names``, as a float array."""
        return self._compare_many(
            self.index.doc_id(name), [self.index.doc_id(n) for n in names], min_fragment_length
        )

    def raw_score(self, name1: str, name2: str) -> float:
        """Unnormalised score of :meth:`compare` (a count, or a sum of fingerprint
        weights with ``rarity_weighted=True``): how far two documents are from the
        detection threshold, before conversion to a probability."""
        return self._raw_score(self.index.doc_id(name1), self.index.doc_id(name2))

    def close(self) -> None:
        """Close the index if the comparator opened it from a path."""
        if self._owns_index:
            self.index.close()

    # ---------------------------------------------------------- internal ids

    def _compare(self, doc_id1: int, doc_id2: int, min_fragment_length: float = 1000.0) -> float:
        """:meth:`compare` on internal document ids."""
        return float(self._to_probability(self._raw_score(doc_id1, doc_id2), min_fragment_length))

    def _compare_many(
        self, doc_id: int, doc_ids: Sequence[int], min_fragment_length: float = 1000.0
    ) -> np.ndarray:
        """:meth:`compare_many` on internal document ids.

        The reference document is sorted once and the others are read in disk
        order, which is cheaper than one :meth:`_compare` per pair.
        """
        reference = self.prepare(self.index.forward(doc_id))
        raw = np.fromiter(
            (self._score(reference, self.prepare(entries)) for entries in self.index.forward_batch(doc_ids)),
            dtype=np.float64,
            count=len(doc_ids),
        )
        return self._to_probability(raw, min_fragment_length)

    def _raw_score(self, doc_id1: int, doc_id2: int) -> float:
        """:meth:`raw_score` on internal document ids."""
        return self._score(self.prepare(self.index.forward(doc_id1)), self.prepare(self.index.forward(doc_id2)))

    # ------------------------------------------------------------- scoring

    @staticmethod
    def prepare(entries: np.ndarray) -> Prepared:
        """A document's forward entries as the ``(fp, position)`` arrays of a
        :data:`Prepared` document: ids and positions sorted by fingerprint id."""
        fp = entries["fp"]
        order = np.argsort(fp, kind="stable")
        return fp[order], entries["position"].astype(np.int64)[order]


    @abstractmethod
    def _score(self, doc1: Prepared, doc2: Prepared) -> float:
        """Raw score of two prepared documents (the :math:`n` of :meth:`_to_probability`)."""
        raise NotImplementedError

    def _weights(self, fp_ids: np.ndarray) -> np.ndarray:
        """Scoring weight of each fingerprint id: 1.0 for every fingerprint, or its
        :class:`RarityWeighting` weight when ``rarity_weighted``."""
        if self.weighting is None:
            return np.ones(len(fp_ids), dtype=np.float64)
        return self.weighting(fp_ids)

    def _expected_fingerprints(self, min_fragment_length: float) -> float:
        """Expected shared-fingerprint count :math:`N_0` of a passage of
        ``min_fragment_length`` characters with a word-edit rate of ``edit_rate``
        (see :meth:`_to_probability`)."""
        k = self.index_metadata["length"]
        w = self.index_metadata["window_size"]
        n_kgrams = max(min_fragment_length / self.avg_chars_per_word - k + 1, 1.0)
        corrected_ngrams = (1 - self.edit_rate) ** k * n_kgrams
        return corrected_ngrams * 2 / (w + 1)

    def _to_probability(
        self, raw_score: Union[float, np.ndarray], min_fragment_length: float
    ) -> Union[float, np.ndarray]:
        r"""Convert a raw fingerprint score (or array of them) to a probability.

        **Model.**  Let :math:`n` be the observed score (number of shared fingerprints,
        or sum of their weights) and :math:`L_0` = ``min_fragment_length`` in
        characters.  A passage of :math:`L_0` characters holds about
        :math:`L_0 / \bar{c} - k + 1` k-grams, with :math:`\bar{c}` the average number
        of characters per word (``avg_chars_per_word``, about 5.5 for English and 6
        for Norwegian), and winnowing with window :math:`w` keeps on average a
        fraction :math:`2 / (w + 1)` of them.  A k-gram survives independent word
        edits at rate :math:`\epsilon` with probability :math:`(1 - \epsilon)^k`, so
        the expected number of shared fingerprints for a passage of :math:`L_0`
        characters with a tolerated edit rate :math:`\epsilon` is

        .. math::
            N_0 = (1 - \epsilon)^k \left(\frac{L_0}{\bar{c}} - k + 1\right) \frac{2}{w + 1}

        (:math:`N_0 \approx 31` for :math:`L_0 = 1000`, :math:`\bar{c} = 5.5`,
        :math:`k = 5`, :math:`w = 8`,
        :math:`\epsilon = 0.05`, and :math:`\approx 13` with :math:`\epsilon = 0.2`;
        see :meth:`_expected_fingerprints`).  The edit rate
        :math:`\epsilon` (``edit_rate``) is a tolerance, not a measurement: it sets
        how much editing a passage of :math:`L_0` characters may have undergone and
        still reach :math:`P = 0.5`.  It is a rate of edited *words*: an edit as small
        as a hyphen or a changed quote still alters one token, hence :math:`k`
        k-grams.  The default of 0.05 thus only tolerates a handful of edits in
        a passage of 1000 characters.

        The count varies much less than a Poisson variable with the same mean, because
        winnowing selects fingerprints regularly: every window contains at least one and
        neighbouring k-grams are rarely both selected.  Simulations give a variance of
        0.2–0.6 times the mean depending on the edit rate; ``dispersion`` (default 0.5,
        slightly above the simulated values since real text varies more) sets this
        ratio.  With a normal approximation and continuity correction,

        .. math::
            P(\text{match} \mid n) = \Phi\!\left(
                \frac{n + 0.5 - N_0}{\sqrt{\text{dispersion} \cdot N_0}}\right)

        so that :math:`P \approx 0.5` at :math:`n = N_0` and the transition spans about
        :math:`\pm 2\sqrt{\text{dispersion} \cdot N_0}` (:math:`\pm 8` fingerprints
        in the example above).

        **Calibration.**  Passages edited more heavily than :math:`\epsilon` lose
        further fingerprints and must be proportionally longer than :math:`L_0` to
        reach the same probability.

        **Rarity weighting.**  With ``rarity_weighted=True`` the score is a sum of
        weights :math:`W` normalised to mean 1 over fingerprint occurrences, so its
        mean is still :math:`N_0`, but a random sum of unequal terms has variance
        :math:`\mathrm{Var}(n)\,E[W]^2 + E[n]\,\mathrm{Var}(W)`, i.e. the effective
        dispersion becomes :math:`\text{dispersion} + E[W^2] - 1`; both moments are
        estimated by :class:`RarityWeighting` when the comparator is created.
        """
        N0 = self._expected_fingerprints(min_fragment_length)
        return ndtr((np.asarray(raw_score, dtype=np.float64) + 0.5 - N0) / np.sqrt(self._score_dispersion * N0))

    def min_score(self, min_fragment_length: float = 1000.0, min_probability: float = 0.5) -> float:
        """Smallest raw score whose probability (see :meth:`_to_probability`) reaches
        ``min_probability`` for passages of ``min_fragment_length`` characters."""
        if not 0.0 < min_probability < 1.0:
            raise ValueError("min_probability must lie strictly between 0 and 1")
        N0 = self._expected_fingerprints(min_fragment_length)
        return max(0.0, float(N0 - 0.5 + ndtri(min_probability) * np.sqrt(self._score_dispersion * N0)))


class NbSharedFingerprintsComparator(_BaseComparator):
    """Compare two documents by the number of distinct fingerprints they share —
    the plain count, or a rarity-weighted sum (IDF-like, see :class:`RarityWeighting`).

    The score is symmetric and ignores where the shared fingerprints sit in the
    documents.  See :class:`_BaseComparator` for the parameters.
    """

    def _score(self, doc1: Prepared, doc2: Prepared) -> float:
        return float(self._weights(shared_fingerprints(doc1[0], doc2[0])).sum())


class FingerprintChainComparator(_BaseComparator):
    """Compare two documents by the weight of the largest spatial cluster of the
    fingerprints they share.

    Every pair of occurrences of a shared fingerprint is a point
    ``(position_in_doc1, position_in_doc2 - position_in_doc1)``; a copied passage
    shows up as a dense cluster of points of near-constant offset, while
    coincidental matches scatter.  Points are clustered with the rectangle method
    (:func:`cluster_rectangle`) and the score is the weight of the heaviest cluster
    (:func:`largest_cluster_weight`), each distinct fingerprint counted once per
    cluster.  The neighbourhood is symmetric in the two documents (a gap is measured
    in the document that did not receive an insertion, see
    :func:`cluster_rectangle`), so the score is too.

    Parameters
    ----------
    index : str or ForwardIndex
        An opened forward index, or the path of its directory.
    rarity_weighted : bool
        If ``True``, score by the largest rarity-weighted cluster sum rather than
        the largest cluster count (default: ``False``).
    dispersion : float
        See :class:`_BaseComparator` (default: 0.5).
    edit_rate : float
        See :class:`_BaseComparator` (default: :data:`DEFAULT_EDIT_RATE`).
    avg_chars_per_word : float or None
        See :class:`_BaseComparator` (default: estimated from the index).
    position_threshold : int
        Maximum gap between neighbouring matches, in characters, measured in the
        document where it is smaller (the one without an insertion): the longest
        stretch without a shared fingerprint that a passage survives (default:
        200, about 35 words -- the gap a single edited word can open with
        ``k = 5``, ``w = 8``: ``k + 2w - 1`` k-grams).
    offset_threshold : int
        Maximum difference in position offset between neighbours, in characters:
        the longest insertion or deletion between two consecutive matches, in
        either document, that keeps them aligned (default: 70, about 12 words).
    min_cluster_size : int
        Minimum number of matched position pairs for a cluster to be kept;
        repeated fingerprints can contribute multiple pairs.  Smaller clusters
        are noise (default: 5).

    """

    def __init__(
        self,
        index: Union[str, ForwardIndex],
        rarity_weighted: bool = False,
        dispersion: float = 0.5,
        edit_rate: float = DEFAULT_EDIT_RATE,
        position_threshold: int = DEFAULT_POSITION_THRESHOLD,
        offset_threshold: int = DEFAULT_OFFSET_THRESHOLD,
        min_cluster_size: int = 5,
        avg_chars_per_word: Optional[float] = None,
    ):
        super().__init__(
            index,
            rarity_weighted=rarity_weighted,
            dispersion=dispersion,
            edit_rate=edit_rate,
            avg_chars_per_word=avg_chars_per_word,
        )
        if position_threshold < 0 or offset_threshold < 0:
            raise ValueError("position_threshold and offset_threshold must be non-negative")
        if min_cluster_size < 1:
            raise ValueError("min_cluster_size must be at least 1")
        self.position_threshold = position_threshold
        self.offset_threshold = offset_threshold
        self.min_cluster_size = min_cluster_size

    def _score(self, doc1: Prepared, doc2: Prepared) -> float:
        summaries = self._summaries(doc1, doc2)
        return float(summaries["score"].max()) if len(summaries) else 0.0

    # ------------------------------------------------------------- chains

    def chains(self, name1: str, name2: str, min_fragment_length: float = 1000.0,
               min_probability: float = 0.5, exact_bounds: bool = False) -> np.ndarray:
        """Passages shared by documents ``name1`` and ``name2`` (external names), as
        a ``CHAIN_DTYPE`` array ordered by position in the first document.

        A passage is a cluster of shared fingerprints whose weight gives at least
        ``min_probability`` for ``min_fragment_length`` characters (see
        :meth:`min_score`); its spans are character offsets, ``start`` to ``end``
        (exclusive), from the first matched k-gram to the start of the last one
        (see :data:`CHAIN_DTYPE`).  With ``exact_bounds``, the two texts are read
        back from the corpus and the spans extended to the exact passage
        (:func:`settle_chains`).
        """
        chains = self._chains(self.index.doc_id(name1), self.index.doc_id(name2), min_fragment_length, min_probability)
        if exact_bounds and len(chains):
            text1, text2 = (doc["text"] for doc in self.index.retrieve_docs([name1, name2]))
            chains = settle_chains(chains, text1, text2)
        return chains

    def chains_many(self, name: str, names: Sequence[str], min_fragment_length: float = 1000.0,
                    min_probability: float = 0.5, exact_bounds: bool = False) -> List[np.ndarray]:
        """:meth:`chains` of ``name`` against each of ``names``."""
        found = self._chains_many(
            self.index.doc_id(name), [self.index.doc_id(n) for n in names], min_fragment_length, min_probability
        )
        if exact_bounds and any(len(c) for c in found):
            text, *texts = (doc["text"] for doc in self.index.retrieve_docs([name, *names]))
            found = [settle_chains(c, text, t) if len(c) else c for c, t in zip(found, texts)]
        return found

    def _chains(self, doc_id1: int, doc_id2: int, min_fragment_length: float = 1000.0,
                min_probability: float = 0.5) -> np.ndarray:
        """:meth:`chains` on internal document ids."""
        return self.chains_of_entries(
            self.index.forward(doc_id1), self.index.forward(doc_id2), min_fragment_length, min_probability
        )

    def _chains_many(self, doc_id: int, doc_ids: Sequence[int], min_fragment_length: float = 1000.0,
                     min_probability: float = 0.5) -> List[np.ndarray]:
        """:meth:`chains_many` on internal document ids (the others are read in disk order)."""
        reference = self.prepare(self.index.forward(doc_id))
        threshold = self.min_score(min_fragment_length, min_probability)
        return [
            self.chains_of_prepared(reference, self.prepare(entries), threshold)
            for entries in self.index.forward_batch(doc_ids)
        ]

    def chains_of_entries(self, entries1: np.ndarray, entries2: np.ndarray,
                          min_fragment_length: float = 1000.0, min_probability: float = 0.5) -> np.ndarray:
        """:meth:`chains` of two documents given as their forward entries, for callers
        that have already read them."""
        threshold = self.min_score(min_fragment_length, min_probability)
        return self.chains_of_prepared(self.prepare(entries1), self.prepare(entries2), threshold)

    def chains_of_prepared(self, doc1: Prepared, doc2: Prepared, min_score: float) -> np.ndarray:
        """Chains of score at least ``min_score`` (see :meth:`min_score`) of two
        documents prepared with :meth:`prepare`, ordered by position in the first."""
        # Unweighted, a chain cannot outweigh the distinct fingerprints the documents share.
        min_shared = 0.0 if self.weighting is not None else min_score
        return self._filter_chains(self._summaries(doc1, doc2, min_shared), min_score)

    def _summaries(self, doc1: Prepared, doc2: Prepared, min_shared: float = 0.0) -> np.ndarray:
        """Every cluster of shared fingerprints of two prepared documents, as a
        ``CHAIN_DTYPE`` array (unfiltered, in order of first appearance); none if
        they share fewer than ``min_shared`` distinct fingerprints."""
        fp, p1, p2 = shared_pairs(doc1[0], doc1[1], doc2[0], doc2[1], min_shared)
        if not len(fp):
            return np.empty(0, dtype=CHAIN_DTYPE)
        labels = cluster_rectangle(
            p1, p2 - p1, self.position_threshold, self.offset_threshold, self.min_cluster_size
        )
        weight, n_fp, lo1, hi1, lo2, hi2 = cluster_summaries(labels, fp, p1, p2, self._weights(fp))
        chains = np.empty(len(weight), dtype=CHAIN_DTYPE)
        chains["score"] = weight
        chains["n_fingerprints"] = n_fp
        chains["start1"], chains["end1"] = lo1, hi1 + 1
        chains["start2"], chains["end2"] = lo2, hi2 + 1
        return chains

    @staticmethod
    def _filter_chains(chains: np.ndarray, threshold: float) -> np.ndarray:
        kept = chains[chains["score"] >= threshold]
        return kept[np.argsort(kept["start1"], kind="stable")]


def settle_chains(chains: np.ndarray, text1: str, text2: str) -> np.ndarray:
    """A copy of ``chains`` (:data:`CHAIN_DTYPE`) with the exact spans of the
    passages in ``text1`` and ``text2``, the texts of the two documents they were
    computed from (see ``utils.exact_bounds``: each span is extended token by token
    from the matched k-grams, in lock-step in the two texts)."""
    settled = chains.copy()
    for c in settled:
        c["start1"], c["end1"], c["start2"], c["end2"] = utils.exact_bounds(
            text1, text2, int(c["start1"]), int(c["end1"]), int(c["start2"]), int(c["end2"])
        )
    return settled


class RarityWeighting:
    r"""IDF-like fingerprint weights, on the scale of a plain fingerprint count.

    A fingerprint found in ``df`` of the ``N`` indexed documents gets the raw weight
    :math:`\log(1 + N / df)` (:meth:`raw`).  Raw weights are divided by their mean
    over fingerprint *occurrences* — a fingerprint met in running text is drawn
    with probability proportional to its frequency, for which ``df`` is the proxy
    the index provides — so that a verbatim passage of :math:`n`
    fingerprints still scores :math:`n` on average and the count-based probability
    model of :meth:`_BaseComparator._to_probability` applies unchanged.  Summing
    unequal weights :math:`W` does widen the score distribution: its
    variance-to-mean ratio grows by :math:`E[W^2] / E[W]^2 - 1`
    (``extra_dispersion``).  Both moments are estimated when the object is
    created, from a sample of the index's ``df`` array.

    Attributes
    ----------
    mean : float
        Mean raw weight over fingerprint occurrences (the normalisation constant).
    extra_dispersion : float
        :math:`E[W^2] / E[W]^2 - 1` of the scaled weights.

    """

    def __init__(self, index: ForwardIndex):
        self.index = index
        counts = self._sample_df(index.df).astype(np.float64)
        if counts.sum() == 0:  # index without fingerprints
            self.mean, self.extra_dispersion = 1.0, 0.0
        else:
            raw = self.raw(counts)
            self.mean = float(np.average(raw, weights=counts))
            self.extra_dispersion = float(np.average(raw**2, weights=counts)) / self.mean**2 - 1.0

    def raw(self, df: np.ndarray) -> np.ndarray:
        """Unscaled weight ``log(1 + N / df)`` of fingerprints with (positive) document frequency ``df``."""
        return np.log1p(self.index.num_documents / df)

    def __call__(self, fp_ids: np.ndarray) -> np.ndarray:
        """Scaled weight of each fingerprint id in ``fp_ids``."""
        df = np.asarray(self.index.df[np.asarray(fp_ids)], dtype=np.float64)
        return self.raw(df) / self.mean

    @staticmethod
    def _sample_df(df: np.ndarray, n_chunks: int = 1000, chunk_size: int = 10_000) -> np.ndarray:
        """Document frequencies of up to n_chunks * chunk_size fingerprints, read as
        evenly spaced contiguous chunks of the (possibly memory-mapped) array.

        The fingerprints are stored in hash order, which is unrelated to their
        frequency, so the chunks form a random sample, and the moments are estimated
        at a tiny fraction of the I/O of a full pass over a multi-GB array.
        """
        n = len(df)
        if n <= n_chunks * chunk_size:
            return np.asarray(df)
        starts = np.linspace(0, n - chunk_size, n_chunks).astype(np.int64)
        return np.concatenate([df[s : s + chunk_size] for s in starts])


# ---------------------------------------------------------------------------
# Comparison kernels: shared fingerprints of two fingerprint-sorted entry lists.
# ---------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def shared_fingerprints(fp1: np.ndarray, fp2: np.ndarray) -> np.ndarray:
    """Distinct fingerprint ids present in both ``fp1`` and ``fp2``, increasing.

    Both inputs must be sorted (repeats allowed): this is one merge pass.
    """
    n1, n2 = len(fp1), len(fp2)
    out = np.empty(min(n1, n2), fp1.dtype)
    i = j = k = 0
    while i < n1 and j < n2:
        a, b = fp1[i], fp2[j]
        if a < b:
            i += 1
        elif b < a:
            j += 1
        else:
            out[k] = a
            k += 1
            while i < n1 and fp1[i] == a:
                i += 1
            while j < n2 and fp2[j] == a:
                j += 1
    return out[:k]


@njit(cache=True, nogil=True)
def shared_pairs(
    fp1: np.ndarray, pos1: np.ndarray, fp2: np.ndarray, pos2: np.ndarray, min_shared: float = 0.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inner join on the fingerprint id of two ``(fp, pos)`` lists sorted by ``fp``.

    Returns aligned arrays ``(fp, p1, p2)`` with one row per pair of occurrences
    of a shared fingerprint (a fingerprint met ``a`` times in one document and
    ``b`` times in the other yields ``a * b`` rows).  Positions are int64.
    Empty arrays if fewer than ``min_shared`` distinct fingerprints are shared,
    which the counting pass tells before any row is built.
    """
    n1, n2 = len(fp1), len(fp2)
    # First pass counts the pairs so that the outputs are allocated once.
    total = 0
    n_shared = 0
    i = j = 0
    while i < n1 and j < n2:
        a, b = fp1[i], fp2[j]
        if a < b:
            i += 1
        elif b < a:
            j += 1
        else:
            i0, j0 = i, j
            while i < n1 and fp1[i] == a:
                i += 1
            while j < n2 and fp2[j] == a:
                j += 1
            total += (i - i0) * (j - j0)
            n_shared += 1
    if n_shared < min_shared:
        total = 0
    fp = np.empty(total, fp1.dtype)
    p1 = np.empty(total, np.int64)
    p2 = np.empty(total, np.int64)
    if total == 0:
        return fp, p1, p2
    k = 0
    i = j = 0
    while i < n1 and j < n2:
        a, b = fp1[i], fp2[j]
        if a < b:
            i += 1
        elif b < a:
            j += 1
        else:
            i0, j0 = i, j
            while i < n1 and fp1[i] == a:
                i += 1
            while j < n2 and fp2[j] == a:
                j += 1
            for x in range(i0, i):
                for y in range(j0, j):
                    fp[k] = a
                    p1[k] = pos1[x]
                    p2[k] = pos2[y]
                    k += 1
    return fp, p1, p2


# ---------------------------------------------------------------------------
# Clustering kernels: scoring a set of matched position pairs.
# ---------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def _find(parent: np.ndarray, i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(cache=True, nogil=True)
def cluster_rectangle(
    pos: np.ndarray,
    offset: np.ndarray,
    position_threshold: int,
    offset_threshold: int,
    min_cluster_size: int,
) -> np.ndarray:
    """Cluster matched position pairs by rectangle-neighbourhood connected components.

    Two points are *connected* iff ``|Δoffset| <= offset_threshold`` and the gap
    between them in *one* of the two documents is at most ``position_threshold``:
    ``min(|Δpos|, |Δpos + Δoffset|) <= position_threshold``, where ``Δpos`` is the
    gap in the first document and ``Δpos + Δoffset`` the gap in the second.  An
    insertion between two matches widens the gap in the document that received it
    by its length, so measuring the gap in the other document makes an insertion of
    up to ``offset_threshold`` characters tolerated whichever document it is in, and
    the criterion symmetric in the two documents; with no insertion both gaps are
    equal and the criterion is the plain rectangle.  Connected components form the
    clusters.  Components with fewer than ``min_cluster_size`` points are noise.

    Points are swept in ``pos`` order, each one unioned with the following points
    while ``Δpos`` stays within ``position_threshold + offset_threshold`` (beyond
    it, the gap in the second document exceeds ``position_threshold`` too), so the
    cost grows with the number of neighbouring pairs rather than quadratically with
    the number of points.

    Parameters
    ----------
    pos, offset : np.ndarray
        Aligned int64 coordinates of the matched pairs: the position in the first
        document and ``position_in_doc2 - position_in_doc1``.

    Returns
    -------
    np.ndarray
        int32 cluster label of each point (numbered 0, 1, ... in order of first
        appearance), −1 for noise.

    """
    n = len(pos)
    labels = np.full(n, -1, np.int32)
    if n == 0:
        return labels
    order = np.argsort(pos, kind="mergesort")
    parent = np.arange(n)
    reach = position_threshold + offset_threshold
    for a in range(n):
        ia = order[a]
        pa, oa = pos[ia], offset[ia]
        for b in range(a + 1, n):
            ib = order[b]
            gap1 = pos[ib] - pa
            if gap1 > reach:
                break
            d = offset[ib] - oa
            if d > offset_threshold or d < -offset_threshold:
                continue
            gap2 = gap1 + d  # the gap in the second document
            if gap2 < 0:
                gap2 = -gap2
            if gap1 <= position_threshold or gap2 <= position_threshold:
                ra, rb = _find(parent, ia), _find(parent, ib)
                if ra != rb:
                    if ra < rb:
                        parent[rb] = ra
                    else:
                        parent[ra] = rb
    root = np.empty(n, np.int64)
    size = np.zeros(n, np.int64)
    for i in range(n):
        root[i] = _find(parent, i)
        size[root[i]] += 1
    new_id = np.full(n, -1, np.int32)
    next_id = 0
    for i in range(n):
        r = root[i]
        if size[r] >= min_cluster_size:
            if new_id[r] < 0:
                new_id[r] = next_id
                next_id += 1
            labels[i] = new_id[r]
    return labels




@njit(cache=True, nogil=True)
def cluster_summaries(
    labels: np.ndarray, fp: np.ndarray, p1: np.ndarray, p2: np.ndarray, weights: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-cluster summary of matched position pairs.

    Parameters
    ----------
    labels : np.ndarray
        Cluster label of each matched pair, numbered from 0 (−1 = noise, ignored).
    fp : np.ndarray
        Fingerprint id of each pair.
    p1, p2 : np.ndarray
        Positions of each pair in the two documents.
    weights : np.ndarray
        Weight of each pair's fingerprint (float64, aligned with ``fp``).

    Returns
    -------
    tuple of np.ndarray
        Indexed by cluster label: ``weight`` (sum of the weights of the cluster's
        distinct fingerprints, each counted once), ``n_fingerprints`` (their number),
        ``min_p1``, ``max_p1``, ``min_p2``, ``max_p2``.

    """
    n = len(labels)
    n_clusters = 0
    stride = np.int64(1)
    for i in range(n):
        if labels[i] + 1 > n_clusters:
            n_clusters = labels[i] + 1
        if np.int64(fp[i]) + 1 > stride:
            stride = np.int64(fp[i]) + 1
    weight = np.zeros(n_clusters, np.float64)
    n_fp = np.zeros(n_clusters, np.int64)
    min_p1 = np.full(n_clusters, np.iinfo(np.int64).max, np.int64)
    max_p1 = np.full(n_clusters, np.iinfo(np.int64).min, np.int64)
    min_p2 = np.full(n_clusters, np.iinfo(np.int64).max, np.int64)
    max_p2 = np.full(n_clusters, np.iinfo(np.int64).min, np.int64)
    if n_clusters == 0:
        return weight, n_fp, min_p1, max_p1, min_p2, max_p2
    # Sorting by (cluster, fingerprint) makes the repeats of one fingerprint within
    # a cluster adjacent, so each is weighted once; noise is pushed to the end.
    keys = np.empty(n, np.int64)
    for i in range(n):
        if labels[i] < 0:
            keys[i] = np.int64(n_clusters) * stride
        else:
            keys[i] = np.int64(labels[i]) * stride + np.int64(fp[i])
    order = np.argsort(keys, kind="mergesort")
    prev_key = np.int64(-1)
    for k in range(n):
        i = order[k]
        c = labels[i]
        if c < 0:
            break
        if keys[i] != prev_key:
            weight[c] += weights[i]
            n_fp[c] += 1
            prev_key = keys[i]
        if p1[i] < min_p1[c]:
            min_p1[c] = p1[i]
        if p1[i] > max_p1[c]:
            max_p1[c] = p1[i]
        if p2[i] < min_p2[c]:
            min_p2[c] = p2[i]
        if p2[i] > max_p2[c]:
            max_p2[c] = p2[i]
    return weight, n_fp, min_p1, max_p1, min_p2, max_p2


def largest_cluster_weight(labels: np.ndarray, fp: np.ndarray, weights: np.ndarray) -> float:
    """Largest per-cluster weight of :func:`cluster_summaries` (0.0 when every
    point is noise); positions are not needed and are passed as zeros."""
    zeros = np.zeros(len(labels), np.int64)
    weight = cluster_summaries(labels, fp, zeros, zeros, weights)[0]
    return float(weight.max()) if len(weight) else 0.0
