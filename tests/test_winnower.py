"""Tests of deja_lu.winnower: tokenisation with character offsets, and the
positions of the winnowed fingerprints (character offsets of their k-grams)."""

import re

import numpy as np
import pytest

from deja_lu import winnower
from deja_lu.winnower import Winnower

TEXT = (
    'Hello,  "world"!\tThis is -- believe it -- a test...\n\n'
    "Don't split can't; (parenthesised) words — and\u00a0non-breaking spaces. Fin."
)


def old_tokenize(text, punctuation):
    """The tokenisation before offsets were tracked: strip, then split."""
    if not punctuation:
        text = re.sub(r"[^\w\s]", "", text, flags=re.UNICODE)
    return text.split()


@pytest.mark.parametrize("punctuation", [False, True])
def test_tokenize_with_offsets_matches_the_plain_tokenisation(punctuation):
    w = Winnower(punctuation=punctuation)
    tokens, starts = w.tokenize_with_offsets(TEXT)
    assert tokens == old_tokenize(TEXT, punctuation) == w.tokenize(TEXT)
    assert starts.dtype == np.int64 and len(starts) == len(tokens)
    assert np.all(np.diff(starts) > 0)
    for token, start in zip(tokens, starts.tolist()):
        run = re.match(r"\S+", TEXT[start:]).group()  # the token's run in the original text
        assert start == 0 or TEXT[start - 1].isspace()
        assert (run if punctuation else re.sub(r"[^\w\s]", "", run)) == token
    assert w.tokenize_with_offsets("")[0] == [] and w.tokenize_with_offsets("  -- ... ")[0] == ([] if not punctuation else ["--", "..."])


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


def test_metadata_records_character_positions_and_rejects_token_positions():
    meta = Winnower().to_metadata()
    assert meta["positions"] == winnower.POSITIONS == "char"
    assert Winnower.from_metadata(meta).to_metadata() == meta
    stale = {k: v for k, v in meta.items() if k != "positions"}
    with pytest.raises(ValueError, match="positions"):
        Winnower.from_metadata(stale)
    with pytest.raises(ValueError, match="positions"):
        Winnower.from_metadata({**meta, "positions": "token"})
