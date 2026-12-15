"""Tests of the generation of test documents (experiments/testdocs.py), without any
LLM: the rewriting function of the negatives is replaced by stubs."""

import os
import random
import re
import sys

import numpy as np
import orjson
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip("pyphen")
pytest.importorskip("filelock")
from experiments import testdocs  # noqa: E402

WORDS = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
    "november oscar papa quebec romeo sierra tango uniform victor whiskey yankee zulu"
).split()


def make_text(rng: random.Random, nb_sentences: int) -> str:
    """Prose of nb_sentences sentences of 5 to 6 words (25 characters or more)."""
    sentences = []
    for _ in range(nb_sentences):
        words = [rng.choice(WORDS) for _ in range(rng.randint(5, 6))]
        sentences.append(" ".join(words).capitalize() + ".")
    return " ".join(sentences)


def make_corpus(nb_docs: int, nb_sentences: int, prefix: str = "doc", seed: int = 0) -> testdocs.Corpus:
    rng = random.Random(seed)
    corpus = testdocs.Corpus()
    corpus.data = [{"id": f"{prefix}-{i:04d}", "text": make_text(rng, nb_sentences)} for i in range(nb_docs)]
    return corpus


def write_jsonl(path, docs):
    with open(path, "wb") as f:
        for doc in docs:
            f.write(orjson.dumps(doc) + b"\n")


@pytest.fixture(autouse=True)
def seed_numpy():
    np.random.seed(0)
    random.seed(0)


def test_chunk_max_keeps_words_and_bounds():
    text = make_text(random.Random(0), 30)
    chunks = testdocs.chunk_max(text, 60)
    assert len(chunks) > 5
    assert all(len(c) <= 60 for c in chunks)
    assert " ".join(chunks) == text


def test_head_and_tail_chunks_reach_their_length():
    text = "A one. B two. C three."
    assert testdocs.head_chunk(text, 10) == "A one. B two."
    assert testdocs.tail_chunk(text, 10) == "B two. C three."
    assert testdocs.head_chunk(text, 6) == "A one." and testdocs.tail_chunk(text, 8) == "C three."
    assert testdocs.head_chunk(text, 100) == text and testdocs.tail_chunk(text, 100) == text
    assert testdocs.tail_chunk("", 10) == ""
    # A chunk reaches the asked length within one unit, taken from the right end.
    long_text = make_text(random.Random(1), 60)
    for chunk, ok in ((testdocs.head_chunk(long_text, 300), long_text.startswith), (testdocs.tail_chunk(long_text, 300), long_text.endswith)):
        assert ok(chunk) and 300 <= len(chunk) < 350


def test_test_doc_id():
    assert testdocs.test_doc_id("abcdefgh", testdocs.POSITIVE) == "abcd-pos"
    assert testdocs.test_doc_id("abcdefgh", testdocs.NEGATIVE) == "abcd-neg"
    assert len(testdocs.test_doc_id("xyz-0001", testdocs.POSITIVE)) == len("xyz-0001")


def test_corpus_sampling_without_replacement(tmp_path):
    path = tmp_path / "corpus.jsonl"
    write_jsonl(path, make_corpus(3, 10).data)
    corpus = testdocs.Corpus(str(path), exclude_ids={"doc-0001"})
    assert [doc["id"] for doc in corpus.data] == ["doc-0000", "doc-0002"]

    drawn = {corpus.sample_doc(min_length=10, replace=False)["id"] for _ in range(2)}
    assert drawn == {"doc-0000", "doc-0002"}
    with pytest.raises(testdocs.CorpusExhausted):
        corpus.sample_doc(min_length=10, replace=False)

    corpus = testdocs.Corpus(str(path))
    for _ in range(5):
        corpus.sample_doc(min_length=10)
    assert len(corpus.data) == 3
    with pytest.raises(testdocs.CorpusExhausted):
        corpus.sample_doc(min_length=10_000)


def test_sample_out_of_corpus_reads_again_without_replacement(tmp_path):
    path, sample = tmp_path / "other.jsonl", tmp_path / "sample.jsonl"
    write_jsonl(path, make_corpus(50, 10, prefix="other").data)
    # Skipping 99% of 50 documents cannot give 30 in one pass.
    testdocs.sample_out_of_corpus(str(path), str(sample), 30)
    with open(sample, "rb") as f:
        ids = [orjson.loads(line)["id"] for line in f]
    assert len(ids) == len(set(ids)) == 30


# ------------------------------------------------------------------ negatives


def identity(chunks, nb_round):
    return list(chunks)


def unrelated(chunks, nb_round):
    return [f"{i:05d} 00000 11111 22222" for i in range(len(chunks))]


def test_negative_rewrite_shuffles_and_rewrites():
    corpus = make_corpus(1, 20)
    calls = []

    def recording(chunks, nb_round):
        calls.append(list(chunks))
        return identity(chunks, nb_round)

    gen = testdocs.NegativeGenerator(corpus, paraphrase=recording, sw_threshold=15, chunk_size=60)
    text = corpus.data[0]["text"]
    rewritten = gen.rewrite(text, 1)
    assert len(calls) == 1 and calls[0] != testdocs.chunk_max(text, 60)  # shuffled
    assert sorted(calls[0]) == sorted(testdocs.chunk_max(text, 60))
    assert rewritten != text and sorted(rewritten.split()) == sorted(text.split())


def test_negative_sample_stops_below_threshold():
    corpus = make_corpus(2, 20)
    gen = testdocs.NegativeGenerator(corpus, paraphrase=unrelated, sw_threshold=15, chunk_size=60, max_rounds=3)
    doc = gen.sample()
    assert doc["type"] == testdocs.NEGATIVE
    assert doc["source_doc_id"] in {"doc-0000", "doc-0001"}
    assert doc["id"] == doc["source_doc_id"][:-4] + "-neg"
    assert doc["nb_rounds"] == 1
    assert doc["oracle_score"] < 15
    assert doc["ngram_overlap"] == 0.0
    assert set(doc["text"]) <= set("0123456789 ")
    assert len(corpus.data) == 1  # the source document is used up


def test_negative_sample_gives_up_after_max_rounds():
    corpus = make_corpus(1, 20)
    rounds = []

    def recording(chunks, nb_round):
        rounds.append(nb_round)
        return identity(chunks, nb_round)

    # Shuffled but unchanged sentences of 25+ characters always align above 15
    gen = testdocs.NegativeGenerator(corpus, paraphrase=recording, sw_threshold=15, chunk_size=60, max_rounds=3)
    with pytest.raises(RuntimeError, match="giving up"):
        gen.sample()
    assert rounds == [1, 2, 3]  # the paraphrase function is told the round


def test_first_round_prompt_is_lighter_than_the_next_ones():
    first, second, third = (testdocs.rewrite_prompt("Some {text}.", nb_round) for nb_round in (1, 2, 3))
    assert testdocs.FIRST_ROUND_INSTRUCTION in first and testdocs.NEXT_ROUNDS_INSTRUCTION not in first
    assert testdocs.NEXT_ROUNDS_INSTRUCTION in second and testdocs.FIRST_ROUND_INSTRUCTION not in second
    assert second == third
    assert all("Some {text}." in prompt for prompt in (first, second))


def test_default_slack_is_five_percent():
    gen = testdocs.PositiveGenerator(make_corpus(2, 60), sw_threshold=300)
    assert gen.slack == pytest.approx(15)


# ------------------------------------------------------------------ positives


@pytest.fixture
def positive_generator():
    corpus = make_corpus(2, 60, seed=1)
    other = make_corpus(5, 20, prefix="other", seed=2)
    return testdocs.PositiveGenerator(corpus, other, sw_threshold=300, target_length=1200, slack=30)


def test_select_passage(positive_generator):
    text = positive_generator.corpus.data[0]["text"]
    for _ in range(5):
        passage = positive_generator.select_passage(text)
        assert 310 <= len(passage) < 330
        start = text.find(passage)
        assert start == 0 or text[start - 2 : start] == ". "
    assert positive_generator.select_passage("Too short.") is None


def test_edit_keeps_score_above_threshold(positive_generator):
    text = positive_generator.corpus.data[0]["text"]
    passage = positive_generator.select_passage(text)
    edited, score, nb_edits = positive_generator.edit(passage)
    assert edited != passage
    assert nb_edits >= 1
    assert 300 <= score < 330
    assert positive_generator.aligner.get_largest_region_score(passage, edited) == score


def test_casing_edits_are_never_favoured_and_free_for_the_oracle(positive_generator):
    weights = positive_generator.edit_weights
    assert len(weights) == len(positive_generator.edit_functions) and weights.sum() == pytest.approx(1.0)
    casing = positive_generator.edit_functions.index(positive_generator.change_casing)
    assert weights[casing] <= min(np.delete(weights, casing))  # drawn no more often than any other edit
    text = positive_generator.select_passage(positive_generator.corpus.data[0]["text"])
    recased = positive_generator.change_casing(text)
    assert recased != text and recased.lower() == text.lower()
    # The oracle is case-insensitive: a casing change keeps the full score.
    aligner = positive_generator.aligner
    assert aligner.get_largest_region_score(text, recased) == aligner.get_largest_region_score(text, text)
    strict = testdocs.aligner.LocalAligner(case_sensitive=True)
    assert strict.get_largest_region_score(text, recased) < strict.get_largest_region_score(text, text)
    # The regions keep the offsets of the original texts, whatever the case.
    region = aligner.run("xx " + text.upper(), text).regions[0]
    assert (region["start1"], region["end1"], region["start2"], region["end2"]) == (3, 3 + len(text), 0, len(text))


@pytest.mark.parametrize(
    "text, switched",
    [
        ('"ab"', "“ab”"),
        ('"ab"', "«ab»"),
        ("«ab»", '"ab"'),
        ("a-b", "a\N{NON-BREAKING HYPHEN}b"),
        ("a b", "a\N{NO-BREAK SPACE}b"),
        ("a\N{NARROW NO-BREAK SPACE}b", "a b"),
        ("1,000", "1\N{NARROW NO-BREAK SPACE}000"),
        ("abcdef", "abc\N{SOFT HYPHEN}def"),
        ("abc\N{SOFT HYPHEN}def", "abcdef"),
        ("\N{LATIN SMALL LETTER E WITH ACUTE}", "e\N{COMBINING ACUTE ACCENT}"),
        ("e\N{COMBINING ACUTE ACCENT}", "\N{LATIN SMALL LETTER E WITH ACUTE}"),
        ("\N{LATIN SMALL LETTER E WITH ACUTE}", "e"),
        ("\N{LATIN SMALL LETTER E WITH ACUTE}", "&eacute;"),
        ("A & B", "A &amp; B"),
        ("A &amp; B", "A & B"),
        ("a <= b", "a ≤ b"),
        ("5 km2", "5 km²"),
        ("1/2", "½"),
        ("½", "1/2"),
    ],
)
def test_switch_normalisation(positive_generator, text, switched):
    assert switched in {positive_generator.switch_normalisation(text) for _ in range(300)}


def test_switch_normalisation_changes_the_text_whenever_it_can(positive_generator):
    # A letter without decomposed form is not a switch: another one is applied instead.
    assert all(positive_generator.switch_normalisation("ø b") != "ø b" for _ in range(100))
    assert positive_generator.switch_normalisation("ab") == "ab"


def test_change_formatting_only_adds_markdown(positive_generator):
    text = positive_generator.select_passage(positive_generator.corpus.data[0]["text"])
    formatted = {positive_generator.change_formatting(text) for _ in range(500)} - {text}
    for marker in testdocs.BLOCK_MARKERS:
        assert any("\n\n" + marker.format(i=1) in f for f in formatted)
    for inline_format in testdocs.INLINE_FORMATS:
        before, after = inline_format.split("{}")
        assert any(before in f and after in f for f in formatted)

    words = re.findall("[A-Za-z]+", text)
    full_score = positive_generator.aligner.get_largest_region_score(text, text)
    for f in formatted:
        assert re.findall("[A-Za-z]+", f.replace("https://example.com", "")) == words
    for f in sorted(formatted)[:20]:  # the oracle sees the formatting, at a limited cost
        assert full_score - 30 < positive_generator.aligner.get_largest_region_score(text, f) < full_score


def test_change_formatting_leaves_texts_without_room_alone(positive_generator):
    assert all(positive_generator.change_formatting("") == "" for _ in range(20))
    # A single sentence is never put on its own line, but its words can be formatted.
    formatted = {positive_generator.change_formatting("Alpha bravo.") for _ in range(100)}
    assert "Alpha bravo." in formatted and len(formatted) > 1
    assert not any("\n" in f for f in formatted)


def test_lowercase_codepoints_preserves_length():
    text = "Straße İstanbul ÀB"
    folded = testdocs.aligner.lowercase_codepoints(np.frombuffer(text.encode("utf-32le"), dtype=np.uint32))
    assert len(folded) == len(text)
    assert "".join(map(chr, folded.tolist())) == "straße İstanbul àb"  # İ has a two-codepoint lowercase: kept
    assert len(testdocs.aligner.lowercase_codepoints(np.empty(0, dtype=np.uint32))) == 0


def test_pad_before_and_after(positive_generator):
    text = "Central passage of the test document."
    padded, meta = positive_generator.pad(text)
    assert len(padded) >= 1200
    assert text in padded
    assert meta["before"] or meta["after"]
    if meta["before"]:
        assert padded.startswith(meta["before"][0]["added"])
    if meta["after"]:
        assert padded.endswith(meta["after"][-1]["added"])
    assert all(p["doc_id"].startswith("other") for p in meta["before"] + meta["after"])
    # The span locates the text within the padding, which is listed by document id.
    start, end = meta["passage_span"]
    assert padded[start:end] == text
    assert start == sum(len(p["added"]) + 1 for p in meta["before"])
    assert meta["padding_doc_ids"] == [p["doc_id"] for p in meta["before"] + meta["after"]]

    positive_generator.target_length = 0
    expected = {"before": [], "after": [], "passage_span": [0, len(text)], "padding_doc_ids": []}
    assert positive_generator.pad(text) == (text, expected)


def test_padding_documents_are_used_once_until_the_sample_is_exhausted(positive_generator, capsys):
    # Five padding documents of about 700 characters, two to four of them per padding
    # of 800 characters: no document is reused until all five have been used.
    text = "x" * 400
    all_ids = {doc["id"] for doc in positive_generator.other_corpus.data}
    drawn, first_pass = [], set()
    while len(drawn) < len(all_ids):
        ids = positive_generator.pad(text)[1]["padding_doc_ids"]
        assert len(set(ids)) == len(ids)  # never the same document twice in one positive
        if len(drawn) + len(ids) <= len(all_ids):
            assert not set(ids) & set(drawn)  # no reuse before the sample is exhausted
            first_pass.update(ids)
        drawn += ids
    assert set(drawn) == all_ids
    positive_generator.pad(text)  # past the sample: documents are reused, with a warning
    assert "reusing them (pass 2)" in capsys.readouterr().out
    # Padding documents used by a previous run are left for last: a generator told
    # the first-pass documents were used draws the others first.
    rest = all_ids - first_pass
    fresh = testdocs.PositiveGenerator(
        positive_generator.corpus, positive_generator.other_corpus, sw_threshold=300, target_length=1200, slack=30,
        used_padding_ids=first_pass,
    )
    ids = fresh.pad(text)[1]["padding_doc_ids"]
    assert len(set(ids) & first_pass) == max(0, len(ids) - len(rest))


def test_positive_sample(positive_generator):
    doc = positive_generator.sample()
    assert doc["type"] == testdocs.POSITIVE
    assert doc["id"] == doc["source_doc_id"][:-4] + "-pos"
    assert doc["oracle_score"] >= 300
    assert 310 <= doc["fragment_length"] < 330
    assert doc["nb_edits"] >= 1
    assert len(doc["text"]) >= 1200
    assert positive_generator.aligner.get_largest_region_score(doc["source_text"], doc["text"]) >= 300
    assert len(positive_generator.corpus.data) == 1
    # The span is the edited passage between the paddings.
    start, end = doc["passage_span"]
    assert start == sum(len(p["added"]) + 1 for p in doc["before"])
    assert end == len(doc["text"]) - sum(len(p["added"]) + 1 for p in doc["after"])
    assert positive_generator.aligner.get_largest_region_score(doc["source_text"], doc["text"][start:end]) >= 300
    assert doc["padding_doc_ids"] == [p["doc_id"] for p in doc["before"] + doc["after"]]


# ------------------------------------------------------------------- pipeline


def test_append_until_stops_when_corpus_exhausted(tmp_path):
    path = tmp_path / "out.jsonl"
    produced = iter([{"id": "a"}, {"id": "b"}])

    def make_doc():
        try:
            return next(produced)
        except StopIteration:
            raise testdocs.CorpusExhausted("no documents left")

    testdocs._append_until(str(path), 5, make_doc)
    assert testdocs.count_lines(str(path)) == 2


def test_append_until_stop_condition(tmp_path):
    path = tmp_path / "out.jsonl"
    produced = iter([{"id": "a"}, {"id": "b"}, {"id": "c"}])
    testdocs._append_until(str(path), 5, lambda: next(produced), stop=lambda: testdocs.count_lines(str(path)) >= 1)
    assert testdocs.count_lines(str(path)) == 1


def test_append_until_skips_sources_used_by_other_jobs(tmp_path):
    path = tmp_path / "out.jsonl"
    write_jsonl(path, [{"id": "x-neg", "source_doc_id": "x0000"}])  # written by another job
    produced = iter([{"id": "x-neg", "source_doc_id": "x0000"}, {"id": "y-neg", "source_doc_id": "y0000"}])

    testdocs._append_until(str(path), 2, lambda: next(produced))
    with open(path, "rb") as f:
        assert [orjson.loads(line)["source_doc_id"] for line in f] == ["x0000", "y0000"]
    assert testdocs.used_source_ids(str(path)) == {"x0000", "y0000"}


def test_used_padding_ids(tmp_path):
    path = tmp_path / "pos.jsonl"
    assert testdocs.used_padding_ids(str(path)) == set()
    write_jsonl(path, [{"id": "a-pos", "padding_doc_ids": ["o1", "o2"]}, {"id": "b-pos", "padding_doc_ids": ["o2", "o3"]}, {"id": "c-pos"}])
    assert testdocs.used_padding_ids(str(path)) == {"o1", "o2", "o3"}


def test_merge_test_documents(tmp_path):
    pos_path, neg_path, out_path = (str(tmp_path / f) for f in ("pos.jsonl", "neg.jsonl", "out.jsonl"))
    write_jsonl(pos_path, [{"id": f"p{i}-pos", "text": "p", "source_doc_id": f"p{i}0000", "source_text": "s", "before": [], "passage_span": [0, 1], "padding_doc_ids": []} for i in range(3)])
    write_jsonl(neg_path, [{"id": f"n{i}-neg", "text": "n", "source_doc_id": f"n{i}0000", "source_text": "s"} for i in range(3)])

    testdocs.merge_test_documents(pos_path, neg_path, out_path, nb_docs=4, seed=0)
    with open(out_path, "rb") as f:
        docs = [orjson.loads(line) for line in f]
    assert len(docs) == 4
    assert sorted(d["type"] for d in docs) == ["negative"] * 2 + ["positive"] * 2
    assert len({d["id"] for d in docs}) == 4
    assert all("source_text" not in d and "before" not in d for d in docs)
    assert all(d["passage_span"] == [0, 1] and d["padding_doc_ids"] == [] for d in docs if d["type"] == "positive")

    # A complete file is left untouched by a second (concurrent) job
    before = open(out_path, "rb").read()
    testdocs.merge_test_documents(pos_path, neg_path, out_path, nb_docs=4, seed=1)
    assert open(out_path, "rb").read() == before

    with pytest.raises(ValueError, match="only 3"):
        testdocs.merge_test_documents(pos_path, neg_path, out_path, nb_docs=8)
