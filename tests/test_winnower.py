"""Tests of deja_lu.winnower: tokenisation with character offsets, and the
positions of the winnowed fingerprints (character offsets of their k-grams)."""

import re
import unicodedata

import numpy as np
import pytest

from deja_lu import winnower
from deja_lu.winnower import Winnower

TEXT = (
    'Hello,  "world"!\tThis is -- believe it -- a test...\n\n'
    "Don't split can't; (parenthesised) words — and\u00a0non-breaking spaces. Fin."
)


def test_tokenize_with_offsets_splits_words_and_keeps_their_offsets():
    w = Winnower()
    tokens, starts = w.tokenize_with_offsets(TEXT)
    assert tokens == [
        "hello", "world", "this", "is", "believe", "it", "a", "test",
        "don't", "split", "can't", "parenthesised", "words", "and", "non-breaking", "spaces", "fin",
    ]
    assert tokens == w.tokenize(TEXT)
    assert starts.dtype == np.int64 and len(starts) == len(tokens)
    assert np.all(np.diff(starts) > 0)
    for token, start in zip(tokens, starts.tolist()):
        word = winnower._WORD.match(TEXT[start:]).group()  # the token's word in the original text
        assert word.casefold() == token
        assert start == 0 or not TEXT[start - 1].isalnum()
    assert w.tokenize_with_offsets("")[0] == [] and w.tokenize_with_offsets("  -- ... ")[0] == []


def test_tokenisation_splits_on_punctuation_and_keeps_digits():
    tokens, starts = Winnower().tokenize_with_offsets("the end.Next sentence, 2024-05-01 (3.5%) e-post")
    assert tokens == ["the", "end", "next", "sentence", "2024-05-01", "3", "5", "e-post"]
    assert starts.tolist() == [0, 4, 8, 13, 23, 35, 37, 41]


@pytest.mark.parametrize(
    "variant",
    [
        "Det Er En Test Av Normalisering",  # casing
        "det er en test av normalisering",
        "DET ER EN TEST AV NORMALISERING",
        unicodedata.normalize("NFD", "det er en test av normalisering"),  # decomposed accents (none here, but NFD form)
        "det\u00a0er\u2003en test av\nnormalisering",  # exotic whitespace
        "det er en test av normalisering.",  # trailing punctuation
    ],
)
def test_casing_whitespace_and_punctuation_variants_share_fingerprints(variant):
    w = Winnower(length=2, window_size=2)
    reference = w.get_winnowed_fingerprints("det er en test av normalisering")[0]
    assert w.get_winnowed_fingerprints(variant)[0].tolist() == reference.tolist()


def test_token_normalisation_folds_unicode_variants_without_moving_offsets():
    composed, decomposed = "é", unicodedata.normalize("NFD", "é")
    assert len(decomposed) == 2 and composed != decomposed
    t1, s1 = Winnower().tokenize_with_offsets(f"caf{composed} it’s ﬁne")
    t2, s2 = Winnower().tokenize_with_offsets(f"CAF{decomposed} it's fine")
    assert t1 == t2 == ["café", "it's", "fine"]
    assert s1.tolist() == [0, 5, 10] and s2.tolist() == [0, 6, 11]  # offsets follow the original strings
    assert Winnower().tokenize("Straße İstanbul") == ["strasse", "i̇stanbul"]


def test_fingerprint_positions_are_character_offsets_of_their_kgrams():
    w = Winnower(length=3, window_size=4)
    words = [f"w{i}" * (i % 5 + 1) for i in range(40)]  # varying lengths
    text = "   ".join(words) + "\n"
    fps, positions = w.get_winnowed_fingerprints(text)
    tokens, starts = w.tokenize_with_offsets(text)
    assert len(fps) == len(positions) > 0 and np.all(np.diff(positions) > 0)
    token_of_start = {s: i for i, s in enumerate(starts.tolist())}
    for fp, pos in zip(fps.tolist(), positions.tolist()):
        i = token_of_start[pos]  # every position is where a token starts ...
        assert text.startswith(tokens[i], pos)
        # ... and the fingerprint is that of the k-gram starting there.
        assert w.get_token_fingerprints(tokens[i : i + 3])[0] == fp
    # Whitespace layout changes the offsets but not the fingerprints.
    fps_single, positions_single = w.get_winnowed_fingerprints(" ".join(words))
    assert fps_single.tolist() == fps.tolist()
    assert positions_single.tolist() != positions.tolist()


def test_short_documents_still_get_fingerprints():
    w = Winnower(length=3, window_size=4)
    assert len(w.get_winnowed_fingerprints("one two")[0]) == 0  # fewer tokens than k: no k-gram
    fps, positions = w.get_winnowed_fingerprints("one two three")  # a single k-gram
    assert len(fps) == 1 and positions.tolist() == [0]
    fps, positions = w.get_winnowed_fingerprints("one two three four five")  # 3 k-grams < w: one window
    assert len(fps) == 1
    long_text = "one two three four five six seven eight nine ten"
    assert fps[0] in w.get_token_fingerprints(w.tokenize(long_text))  # a k-gram hash of the longer text
    values = np.array([5, 3, 4], dtype=np.uint64)
    selected, where = winnower.winnow(values, 10)
    assert selected.tolist() == [3] and where.tolist() == [1]


def test_metadata_records_the_tokenisation_and_rejects_other_indexes():
    meta = Winnower().to_metadata()
    assert meta["positions"] == winnower.POSITIONS == "char"
    assert meta["tokenization"] == winnower.TOKENIZATION
    assert meta["window_size"] == 8
    assert Winnower.from_metadata(meta).to_metadata() == meta
    for key in ("positions", "tokenization", "hash_method"):
        stale = {k: v for k, v in meta.items() if k != key}
        with pytest.raises(ValueError, match=key):
            Winnower.from_metadata(stale)
    with pytest.raises(ValueError, match="positions"):
        Winnower.from_metadata({**meta, "positions": "token"})
    with pytest.raises(ValueError, match="tokenization"):
        Winnower.from_metadata({**meta, "tokenization": "whitespace", "punctuation": False})
