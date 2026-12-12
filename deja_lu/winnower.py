"""Winnower module for document fingerprinting using the winnowing algorithm.

This module provides a fast implementation of the winnowing algorithm for generating
document fingerprints, which can be used for tasks like plagiarism detection and
document similarity. The implementation is based on the original paper by Schleimer et
al. (2003) and includes optimizations using numba for JIT compilation and NumPy for
efficient array operations.
"""

import re
import unicodedata
from typing import Dict, List, Tuple

import numpy as np
from numba import njit

HASH_METHOD = "polynomial64-fmix64"
# What the position of a fingerprint is: the character offset, in the original
# document string, of the first token of its k-gram.  Recorded in the index
# metadata so that an index built when positions were token indices is refused.
POSITIONS = "char"
# How documents are tokenised (see Winnower.tokenize_with_offsets).  Recorded in
# the index metadata, like HASH_METHOD, so that an index built with another
# tokenisation (whose fingerprints are incomparable) is refused.
TOKENIZATION = "words-nfkc-casefold"
ROLLING_BASE64 = 0x9E3779B185EBCA87

# A word: a run of word characters, possibly joined by apostrophes or hyphens
# (it's, e-post, Nord-Norge).  Any other character separates words, so that text
# whose whitespace was lost at a block boundary ("end.Next") is still split.
# Combining marks are word characters here, which ``\w`` does not grant them: a
# decomposed accent (``e`` + U+0301) must stay in its word for NFKC to recompose it.
_COMBINING = "\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f"
_WORD = re.compile(rf"[\w{_COMBINING}]+(?:['’\-][\w{_COMBINING}]+)*")


def normalize_token(token: str) -> str:
    """The canonical form of a token: NFKC-normalised, casefolded, with the
    typographic apostrophe folded into the ASCII one."""
    return unicodedata.normalize("NFKC", token).casefold().replace("’", "'")


class Winnower:
    """Winnower class for computing document fingerprints using the winnowing
    algorithm."""

    def __init__(
        self,
        length: int = 5,
        window_size: int = 8,
        base: int = ROLLING_BASE64,
    ):
        """Initialize the Winnower with specified parameters.

        Args:
            length: The length of k-grams for fingerprinting.
            window_size: The size of the window for winnowing.
            base: Odd base for the polynomial rolling hash modulo 2**64.

        """
        if length < 1 or window_size < 1:
            raise ValueError("length and window_size must be positive")
        if not isinstance(base, (int, np.integer)) or isinstance(
            base, (bool, np.bool_)
        ):
            raise ValueError("The rolling base must be an integer")
        if not 1 < base < 2**64 or base % 2 == 0:
            raise ValueError(
                "The rolling hash requires an odd base between 3 and 2**64 - 1"
            )
        self.length = length
        self.window_size = window_size
        self.base = int(base)

    def get_winnowed_fingerprints(self, document: str) -> Tuple[np.ndarray, np.ndarray]:
        """Compute winnowed fingerprints for the given document string.

        The process includes tokenization, full-width token hashing, rolling hash
        computation for k-grams, and winnowing to select representative fingerprints.

        Arguments:
            document: The input document as a string.

        Returns:
            A tuple of two NumPy arrays: (winnowed_fingerprints, winnowed_positions) where
            winnowed_fingerprints contains the selected fingerprint values and winnowed_positions
            holds, for each of them, the character offset in ``document`` of the first token
            of its k-gram (see :meth:`tokenize_with_offsets`).  Positions are increasing.

        """
        tokens, starts = self.tokenize_with_offsets(document)

        fingerprints = self.get_token_fingerprints(tokens)

        winnowed_fingerprints, kgram_indexes = winnow(
            fingerprints, self.window_size
        )

        return winnowed_fingerprints, starts[kgram_indexes]

    def get_token_fingerprints(self, tokens: List[str]) -> np.ndarray:
        """Hash every k-gram before winnowing with polynomial64-fmix64."""
        return get_fingerprints64(
            tokens2uint64(tokens), self.length, np.uint64(self.base)
        )

    def to_metadata(self) -> dict:
        return {
            "length": self.length,
            "window_size": self.window_size,
            "base": self.base,
            "hash_method": HASH_METHOD,
            "positions": POSITIONS,
            "tokenization": TOKENIZATION,
        }

    @classmethod
    def from_metadata(cls, meta: dict) -> "Winnower":
        if meta.get("hash_method") != HASH_METHOD:
            raise ValueError(
                f"Unsupported or missing hash_method: {meta.get('hash_method')!r}. "
                f"Rebuild indexes and intermediate shards from source using {HASH_METHOD}; "
                "changing metadata alone cannot convert fingerprints."
            )
        if meta.get("positions") != POSITIONS:
            raise ValueError(
                f"Unsupported or missing positions: {meta.get('positions')!r} (expected {POSITIONS!r}: "
                "character offsets).  Indexes built when positions were token indices must be "
                "rebuilt from source; changing metadata alone cannot convert positions."
            )
        if meta.get("tokenization") != TOKENIZATION:
            raise ValueError(
                f"Unsupported or missing tokenization: {meta.get('tokenization')!r} (expected "
                f"{TOKENIZATION!r}).  Indexes built with another tokenisation must be rebuilt from "
                "source; their fingerprints are not comparable."
            )
        return cls(
            length=meta["length"],
            window_size=meta["window_size"],
            base=meta["base"],
        )

    def get_winnowed_fingerprints_batch(
        self, batch: Dict[str, str]
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Compute winnowed fingerprints for a batch of {doc_id: text} documents.

        Arguments:
            batch: A dictionary mapping doc IDs to their corresponding text strings.

        Returns:
            A dictionary mapping doc IDs to the ``(fingerprints, positions)`` array pair
            of :meth:`get_winnowed_fingerprints`.  The arrays are kept as such: they
            are pickled across processes and appended to the index buffer far more
            cheaply than a list of tuples.

        """
        return {doc_id: self.get_winnowed_fingerprints(text) for doc_id, text in batch.items()}

    def tokenize(self, document: str) -> List[str]:
        """Split the document into tokens (see :meth:`tokenize_with_offsets`)."""
        return self.tokenize_with_offsets(document)[0]

    def tokenize_with_offsets(self, document: str) -> Tuple[List[str], np.ndarray]:
        """Split the document into tokens, with the character offset of each.

        A token is a *word*: a maximal run of word characters (letters, digits,
        underscore), possibly joined by apostrophes or hyphens (``it's``, ``e-post``).
        Any other character separates words, so punctuation never enters a token and
        words glued by a lost space (``end.Next``) are still split.  Each token is
        then normalised (:func:`normalize_token`: NFKC, casefold, ``’`` to ``'``), so
        that casing and typographic variants hash alike.  The offset of a token is
        the index in ``document`` of the first character of its word: normalisation
        is applied per token and never shifts the offsets.

        Returns:
            The list of tokens and an int64 array of their offsets, increasing.
        """
        tokens: List[str] = []
        starts: List[int] = []
        for match in _WORD.finditer(document):
            tokens.append(normalize_token(match.group()))
            starts.append(match.start())
        return tokens, np.array(starts, dtype=np.int64)


@njit(cache=True, nogil=True)
def _hash_token_bytes64(data, offsets):
    result = np.empty(len(offsets) - 1, dtype=np.uint64)
    for token in range(len(result)):
        value = np.uint64(1469598103934665603)
        for position in range(offsets[token], offsets[token + 1]):
            value ^= np.uint64(data[position])
            value *= np.uint64(1099511628211)
        result[token] = value
    return result


def tokens2uint64(tokens: List[str]) -> np.ndarray:
    """Hash UTF-8 bytes in compiled code, retaining the inherited token recurrence."""
    encoded = [token.encode("utf-8") for token in tokens]
    offsets = np.zeros(len(tokens) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(token) for token in encoded])
    return _hash_token_bytes64(
        np.frombuffer(b"".join(encoded), dtype=np.uint8), offsets
    )


@njit(cache=True, nogil=True)
def get_fingerprints64(tokens, length, base=ROLLING_BASE64):
    """Polynomial rolling hash modulo 2**64, followed by the fmix64 finalizer.

    Unsigned wraparound is intentional. Roll the unmixed state; fmix64 is
    applied only to output values. This is not a cryptographic hash.
    """
    if length <= 0 or len(tokens) < length:
        return np.empty(0, dtype=np.uint64)
    unsigned_base = np.uint64(base)
    power = np.uint64(1)
    for _ in range(length):
        power *= unsigned_base
    state = np.uint64(0)
    for position in range(length):
        state = state * unsigned_base + tokens[position]
    state *= unsigned_base
    result = np.empty(len(tokens) - length + 1, dtype=np.uint64)
    for position in range(len(result)):
        if position:
            state = (
                state - tokens[position - 1] * power + tokens[position + length - 1]
            ) * unsigned_base
        value = state
        value ^= value >> np.uint64(33)
        value *= np.uint64(0xFF51AFD7ED558CCD)
        value ^= value >> np.uint64(33)
        value *= np.uint64(0xC4CEB9FE1A85EC53)
        value ^= value >> np.uint64(33)
        result[position] = value
    return result


@njit(cache=True, nogil=True)
def winnow(
    fingerprint_values: np.ndarray, window_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply the winnowing algorithm to select representative fingerprints from the
    sequence of fingerprint values. The algorithm slides a window of the specified size
    over the fingerprint values, selects the minimum value in each window, and emits it
    as a representative fingerprint if its position is different from the last emitted
    one.  A sequence shorter than the window is one window: its minimum is selected,
    so that a short document still has a fingerprint.

    Args:
        fingerprint_values: A NumPy array of fingerprint values computed from the document.
        window_size: The size of the sliding window for winnowing.

    Returns:
        A tuple of two NumPy arrays: (winnowed_fingerprints, winnowed_positions), where
        winnowed_fingerprints contains the selected fingerprint values and winnowed_positions contains
        their corresponding positions in the original sequence.

    """
    n = len(fingerprint_values)
    if window_size <= 0 or n == 0:
        return np.empty(0, dtype=fingerprint_values.dtype), np.empty(0, dtype=np.int32)
    window_size = min(window_size, n)

    # The maximum number of winnowed fingerprints is n - window_size + 1 (one per window), but we may emit
    # fewer due to duplicates. We preallocate arrays of this maximum size and keep track of how many we
    # actually emit.
    size = n - window_size + 1
    tmp_fingerprints = np.empty(size, dtype=fingerprint_values.dtype)
    tmp_positions = np.empty(size, dtype=np.int32)
    out_count = 0
    last_pos = -1

    for i in range(size):
        min_val = fingerprint_values[i]
        min_pos = i

        # Find the minimum fingerprint value and its position in the current window
        for j in range(1, window_size):
            v = fingerprint_values[i + j]
            if v <= min_val:
                min_val = v
                min_pos = i + j

        # Emit only when selected minimum position changes.
        if min_pos != last_pos:
            tmp_fingerprints[out_count] = min_val
            tmp_positions[out_count] = min_pos
            out_count += 1
            last_pos = min_pos

    return tmp_fingerprints[:out_count], tmp_positions[:out_count]
