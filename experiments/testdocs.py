"""Generation of test documents for evaluating the detection of text reuse.

A test document is either a *positive* (it contains a long segment copied, with light
surface edits, from a document of the indexed corpus) or a *negative* (a document of the
corpus rewritten so thoroughly that no segment of it aligns with the original any more).
Whether two texts share a segment is decided by an oracle: the Smith-Waterman (SW) score
of their best local alignment (see ``experiments/aligner.py``).

Positive test documents
    1. A passage of about ``sw_threshold`` characters (default 1000, plus a small
       slack of 5 %) is taken from a corpus document, at sentence boundaries.
    2. Random surface edits are applied to it one at a time (hyphenation, boilerplate
       insertions, switches of unicode normalisation, Markdown formatting and casing
       changes, which the case-insensitive oracle does not even see), until the next
       edit would bring the SW score with the original passage below ``sw_threshold``.
       The score of the positives thus lands just above the threshold, which only
       leaves room for a handful of edits.
    3. The edited passage is padded, before and after, with text from documents that
       are *not* in the corpus, up to the length of the negatives.  Each padding
       document is used once for as long as the out-of-corpus sample lasts, so that
       two positives share padding only when the sample is too small to avoid it;
       the span of the passage within the padded text is recorded (``passage_span``).

Negative test documents
    1. A corpus document is split into chunks of at most 300 characters (at sentence
       boundaries), and the chunks are shuffled.
    2. Every chunk is rewritten by an LLM asked to change some of the words.
    3. If the SW score between the result and the original document is still at least
       ``sw_threshold``, steps 1-2 are repeated on the result, the LLM being now asked
       to change most of the words: a negative is only rewritten as heavily as needed
       to fall below the threshold.

Usage
-----

Every corpus document is used as the source of at most one positive and one negative.
The ``id`` of a test document is derived from the id of its source document, by
replacing its last four characters with ``-pos`` or ``-neg`` (same length).

A JSONL file of test documents (``id``, ``text``, ``type`` and ``source_doc_id`` per
line, plus ``passage_span`` and ``padding_doc_ids`` for the positives; half positives
and half negatives) is built from a corpus in one call::

    python -c "import experiments.testdocs as t; t.build_test_documents(
        '/path/to/corpus_dir',              # corpus file(s): .jsonl, .jsonl.gz, .jsonl.zst
        'eval_data/outofcorpus_sample.jsonl',  # texts NOT in the corpus (pads the positives)
        'eval_data/test_documents.jsonl',
        nb_docs=2000, pos_sw_threshold=1000, neg_sw_threshold=100)"

The out-of-corpus sample can be drawn from a corpus that is not indexed with
``sample_out_of_corpus('/path/to/other_corpus', 'eval_data/outofcorpus_sample.jsonl',
20000)``.

Each step can also be run on its own (for instance to spread the LLM-based negatives
over several GPU jobs appending to the same file), using the same intermediate files:

    1. ``sample_corpus(corpus, nb_docs, 'corpus_sample.jsonl')``
    2. ``generate_negatives('corpus_sample.jsonl', 'negatives.jsonl', 1000, sw_threshold=100)``
    3. ``generate_positives('corpus_sample.jsonl', 'outofcorpus.jsonl', 'positives.jsonl',
       1000, sw_threshold=1000, target_length='negatives.jsonl')``
    4. ``merge_test_documents('positives.jsonl', 'negatives.jsonl', 'test_documents.jsonl', 2000)``

``build_test_documents`` is resumable: it reuses the intermediate files of its work
directory and only tops up the negatives / positives files to the required number of
documents; the work directory is deleted once the final file is written.  Several
jobs can also run it concurrently with the same arguments (e.g. several GPU jobs
submitted at once) to speed up the generation: they share the intermediate files,
which are written under file locks, and the first job to finish writes the merged
file (the others then stop).
"""

import html
import html.entities
import os
import random
import re
import shutil
import unicodedata
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import filelock
import numpy as np
import orjson
import pyphen
import tqdm

from deja_lu import utils
from experiments import aligner

POSITIVE = "positive"
NEGATIVE = "negative"

DEFAULT_LLM = "Qwen/Qwen2-7B-Instruct"

BOILERPLATE_SEGMENTS = [
    "This article is part of our ongoing coverage of [Topic].",
    "Subscribe to our newsletter for the latest updates.",
    "Follow us on social media for more insights.",
    "Related articles: [Link1], [Link2], [Link3].",
    *[f"© 20{i} Company Name. All rights reserved." for i in range(18, 26)],
    "Privacy Policy | Terms of Service | Contact Us",
    "Sign up for our free trial today!",
    "Download our app for the best experience.",
    "Join our community forum to discuss this topic.",
    *[f"{i}/{j}" for j in range(2, 10) for i in range(1, j + 1)],
    "Next Page >",
    *[f"Page {i} of {j}" for j in range(2, 10) for i in range(1, j + 1)],
    "Previous Page <",
    "Share this article: [Facebook] [Twitter] [LinkedIn]",
    "Advertise with us",
    "About Us | Careers | Press | Investors",
    "This content may be subject to copyright.",
    "For more information, visit our website.",
    "Read more: [Link to related article]",
    "Continue reading >",
    "Comments are closed.",
    "Click here to learn more.",
    "Sponsored content.",
    "You may also like:",
    "Back to top.",
    "Log in to continue reading.",
    "Breaking news alerts available.",
    "Read the full report here.",
    "Source: [Link]",
    "Story continues below.",
    "Recommended for you.",
    "Register for free to access more.",
    "This page was last updated recently.",
    "Exclusive content for subscribers.",
    "Watch the video below.",
    "Leave a comment.",
    "See all latest stories.",
]

# Switches of normalisation applied by PositiveGenerator.switch_normalisation: regular
# expressions and what their matches become, either a template (in which \1 is the first
# group) or a function of the match.  Most come in pairs, one for each direction.
NORMALISATION_SWITCHES: List[Tuple[str, Union[str, Callable[[re.Match], str]]]] = [
    # Quotes: straight to curly, guillemets, low-high or LaTeX quotes, and back
    (r'"(.*?)"', r"“\1”"),
    (r"“(.*?)”", r'"\1"'),
    (r'"(.*?)"', r"«\1»"),
    (r"«\s?(.*?)\s?»", r'"\1"'),
    (r'"(.*?)"', r"„\1“"),
    (r"„(.*?)[“”]", r'"\1"'),
    (r'"(.*?)"', r"``\1''"),
    (r"``(.*?)''", r'"\1"'),
    (r"'(.*?)'", r"‘\1’"),
    (r"‘(.*?)’", r"'\1'"),
    # Apostrophes: typographic, or an acute accent used as one
    (r"'", "’"),
    (r"’", "'"),
    (r"(?<=\w)['’](?=\w)", "´"),
    (r"(?<=\w)´(?=\w)", "'"),
    # Dashes: em-dash, en-dash, non-breaking hyphen, minus sign
    (r"--", "—"),
    (r"—", "--"),
    (r"-", "–"),
    (r"–", "-"),
    (r" – ", "—"),
    (r"(?<=\w)—(?=\w)", " – "),
    (r"(?<=\w)-(?=\w)", "\u2011"),
    (r"[\u2010\u2011]", "-"),
    (r"(?<!\S)-(?=\d)", "−"),
    (r"−", "-"),
    # Ellipses
    (r"\.\.\.", "…"),
    (r"…", "..."),
    # Spaces: non-breaking, and narrow ones as thousands separators
    (r"(?<=\S) (?=\S)", "\u00a0"),
    (r"[\u00a0\u2009\u202f]", " "),
    (r"(?<=\d),(?=\d{3}(?!\d))", "\u202f"),
    (r"(?<=\d)[\u00a0\u2009\u202f](?=\d{3}(?!\d))", ","),
    # Invisible characters: soft hyphen within a word (and zero-width space, BOM)
    (r"(?<=[^\W\d_]{3})(?=[^\W\d_]{3})", "\u00ad"),
    (r"[\u00ad\u200b\ufeff]", ""),
    # Accented letters: decomposed (NFD), recomposed (NFC), or stripped of their accent
    (r"[\u00c0-\u024f\u1e00-\u1eff]", lambda m: unicodedata.normalize("NFD", m.group())),
    (r"\w[\u0300-\u036f]+", lambda m: unicodedata.normalize("NFC", m.group())),
    (r"[\u00c0-\u024f\u1e00-\u1eff]", lambda m: unicodedata.normalize("NFD", m.group())[0]),
    # Ligatures (the last three are not expanded by NFKC, and only go one way: "ae" is
    # rarely an "æ")
    (r"fi", "ﬁ"),
    (r"ﬁ", "fi"),
    (r"fl", "ﬂ"),
    (r"ﬂ", "fl"),
    (r"ff", "ﬀ"),
    (r"ﬀ", "ff"),
    (r"ffi", "ﬃ"),
    (r"ﬃ", "ffi"),
    (r"ffl", "ﬄ"),
    (r"ﬄ", "ffl"),
    (r"æ", "ae"),
    (r"œ", "oe"),
    (r"ß", "ss"),
    # Symbols and their ASCII transcriptions
    (r"\(c\)", "©"),
    (r"©", "(c)"),
    (r"\(r\)", "®"),
    (r"®", "(r)"),
    (r"\(tm\)", "™"),
    (r"™", "(tm)"),
    (r"\bNo\. ?(?=\d)", "№ "),
    (r"№ ?", "No. "),
    (r"(?<=\d) x (?=\d)", " × "),
    (r"×", "x"),
    (r"\+/-", "±"),
    (r"±", "+/-"),
    (r"<=", "≤"),
    (r"≤", "<="),
    (r">=", "≥"),
    (r"≥", ">="),
    (r"->", "→"),
    (r"→", "->"),
    (r"(?m)^[-*] ", "• "),
    (r"•", "-"),
    # Exponents and fractions
    (r"\b([cdkm]?m)2\b", r"\1²"),
    (r"²", "2"),
    (r"\b([cdkm]?m)3\b", r"\1³"),
    (r"³", "3"),
    (r"(?<![\d/.])1/2(?![\d/])", "½"),
    (r"(?<!\d)½", "1/2"),
    (r"(?<![\d/.])1/4(?![\d/])", "¼"),
    (r"(?<!\d)¼", "1/4"),
    (r"(?<![\d/.])3/4(?![\d/])", "¾"),
    (r"(?<!\d)¾", "3/4"),
    # HTML entities, as left by an incomplete extraction of the text of a web page
    (
        r'&(?!#?\w+;)|["<>\u00a0-\u00ff–—‘’“”…™]',
        lambda m: f"&{html.entities.codepoint2name[ord(m.group())]};",
    ),
    (r"'", "&#39;"),
    (r"&#?\w+;", lambda m: html.unescape(m.group())),
]

# Markdown formatting added by PositiveGenerator.change_formatting: to a few words within
# a sentence, or at the beginning of whole sentences put on their own lines ({i} is the
# number of the sentence in the list).
INLINE_FORMATS = [
    "**{}**",
    "__{}__",
    "*{}*",
    "_{}_",
    "***{}***",
    "~~{}~~",
    "`{}`",
    "[{}](#)",
    "[{}](https://example.com)",
]
BLOCK_MARKERS = ["# ", "## ", "### ", "- ", "* ", "{i}. ", "> "]

REWRITE_PROMPT = """You are a helpful assistant for paraphrasing text. Your task is to take the input text and produce a new version that retains the meaning but with different words. {instruction}

Here is the input text:
{text}

Just output the paraphrase. DO NOT include any commentary or explanation, either before or after."""

# How much of a chunk the LLM is asked to change: lightly in the first rewriting round
# of a negative, more thoroughly in the rounds that follow, which only the documents
# still aligned with their original go through (see NegativeGenerator).
FIRST_ROUND_INSTRUCTION = "You should change some of the words in each sentence, but you can keep the others as they are."
NEXT_ROUNDS_INSTRUCTION = "You should change most of the words in the text."


def rewrite_prompt(text: str, nb_round: int) -> str:
    """The prompt asking the LLM to rewrite a chunk of text in the given rewriting
    round (counted from 1)."""
    instruction = FIRST_ROUND_INSTRUCTION if nb_round <= 1 else NEXT_ROUNDS_INSTRUCTION
    return REWRITE_PROMPT.format(instruction=instruction, text=text)


def build_test_documents(
    corpus: Union[str, Iterable[str]],
    out_of_corpus_sample: str,
    output_path: str,
    nb_docs: int = 2000,
    pos_sw_threshold: float = 1000,
    neg_sw_threshold: float = 100,
    nb_corpus_docs: int = 10_000,
    work_dir: Optional[str] = None,
    llm_model: str = DEFAULT_LLM,
    seed: Optional[int] = None,
    min_doc_length: int = 3_000,
    max_doc_length: int = 15_000,
    keep_work_dir: bool = False,
) -> str:
    """Build a JSONL file of nb_docs test documents (half positives and half negatives)
    from a corpus in one call, chaining sample_corpus, generate_negatives,
    generate_positives and merge_test_documents.

    The intermediate files are written to work_dir (default: ``<output stem>_work/``
    next to output_path) and reused when present: the corpus sample is kept if it
    already has nb_corpus_docs documents, and the negatives / positives files are only
    topped up to the required number of documents.  A run can thus be interrupted and
    restarted, or complemented by other jobs appending to the same intermediate files
    with generate_negatives / generate_positives.  Once the merged file is written,
    work_dir is deleted (unless keep_work_dir is True); nothing is done if output_path
    already holds nb_docs test documents (delete it to regenerate them).

    Args:
        corpus: corpus file (.jsonl, .jsonl.gz, .jsonl.zst), directory of corpus files,
            or collection of files and directories (the indexed corpus).
        out_of_corpus_sample: JSONL file of documents not in the corpus, used to pad
            the positives.
        output_path: destination JSONL file of the test documents.
        nb_docs: total number of test documents (split 50/50).
        pos_sw_threshold: minimum Smith-Waterman score of the shared segment of the
            positives.
        neg_sw_threshold: Smith-Waterman score the negatives must stay below.
        nb_corpus_docs: size of the corpus sample the test documents are generated from.
        work_dir: directory of the intermediate files.
        llm_model: LLM used to rewrite the negatives (see Paraphraser).
        seed: seed of the final sampling and shuffling.
        min_doc_length, max_doc_length: see sample_corpus.
        keep_work_dir: keep the intermediate files after the merge.

    The positives are padded to the median length of the negatives, each document of
    out_of_corpus_sample being used once for as long as the sample lasts (see
    generate_positives for the size it needs).  Several jobs can
    run this function concurrently on the same output_path (and work_dir) to speed up
    the generation: they share the intermediate files, the first to finish writes
    the merged file and deletes work_dir, and the others stop as soon as they notice
    it (the padding is then not coordinated between jobs: positives generated by
    different jobs may share padding).  Returns output_path.
    """
    if work_dir is None:
        stem = os.path.splitext(os.path.abspath(output_path))[0]
        work_dir = f"{stem}_work"
    nb_neg = nb_docs // 2
    nb_pos = nb_docs - nb_neg

    def done() -> bool:
        return count_lines(output_path) >= nb_docs

    if done():
        print(f"{output_path} already holds {nb_docs} test documents, nothing to do")
        return output_path
    os.makedirs(work_dir, exist_ok=True)

    corpus_sample = os.path.join(work_dir, "corpus_sample.jsonl")
    negatives_path = os.path.join(work_dir, f"negatives_sw{neg_sw_threshold:g}.jsonl")
    positives_path = os.path.join(work_dir, f"positives_sw{pos_sw_threshold:g}.jsonl")

    print(f"[1/4] Corpus sample: {corpus_sample}", flush=True)
    # Several jobs may build the same set of test documents concurrently (to spread
    # the LLM work over GPUs): the corpus sample is written by the first one, under a
    # lock, and the generation steps append to shared files (see _append_until).
    with filelock.FileLock(f"{corpus_sample}.lock"):
        if count_lines(corpus_sample) >= nb_corpus_docs:
            print("      already present, skipping")
        else:
            sample_corpus(
                corpus=corpus, nb_docs=nb_corpus_docs, output_path=corpus_sample, min_length=min_doc_length, max_length=max_doc_length
            )

    print(f"[2/4] {nb_neg} negatives (SW < {neg_sw_threshold}): {negatives_path}", flush=True)
    generate_negatives(
        corpus_sample=corpus_sample, output_path=negatives_path, nb_docs=nb_neg, sw_threshold=neg_sw_threshold, llm_model=llm_model, stop=done
    )
    if done():
        print(f"{output_path} was completed by another job, stopping")
        return output_path
    print(f"[3/4] {nb_pos} positives (SW >= {pos_sw_threshold}): {positives_path}", flush=True)
    generate_positives(
        corpus_sample=corpus_sample,
        out_of_corpus_sample=out_of_corpus_sample,
        output_path=positives_path,
        nb_docs=nb_pos,
        sw_threshold=pos_sw_threshold,
        target_length=negatives_path,
        stop=done,
    )
    if done():
        print(f"{output_path} was completed by another job, stopping")
        return output_path

    print(f"[4/4] Merging into {output_path}", flush=True)
    merge_test_documents(positives_path, negatives_path, output_path, nb_docs, seed)
    if not keep_work_dir:
        print(f"Deleting the intermediate files of {work_dir}", flush=True)
        shutil.rmtree(work_dir, ignore_errors=True)
        try:
            os.remove(f"{output_path}.lock")
        except OSError:
            pass
    return output_path


class CorpusExhausted(RuntimeError):
    """Raised when no document of the corpus (left) satisfies the length bounds."""


class Corpus:
    """Corpus of documents which can be sampled."""

    def __init__(self, jsonl_path: Optional[str] = None, exclude_ids: Iterable[str] = ()):
        """Initialize the Corpus by loading documents from a JSONL file, leaving out
        the documents whose id is in exclude_ids (e.g. the sources of test documents
        generated by a previous run)."""
        exclude = set(exclude_ids)
        self.data = []
        if jsonl_path is not None:
            nb_skipped = 0
            with open(jsonl_path, "rb") as f:
                for line in f:
                    if not line.strip():
                        continue
                    doc = _load_json_line(line)
                    if doc is None:
                        nb_skipped += 1
                    elif doc_id(doc) not in exclude:
                        self.data.append(doc)
            if nb_skipped:
                print(
                    f"Warning: skipped {nb_skipped} unparsable line(s) in {jsonl_path}",
                    flush=True,
                )

    def sample_doc(
        self, min_length: int = 1, max_length: Optional[int] = None, replace: bool = True
    ) -> dict:
        """Sample a document from the corpus whose text length lies within the given
        bounds (by default any non-empty document: the length bounds of the test
        documents are applied when the corpus is sampled, see ``sample_corpus``).
        With replace=False, the document is removed from the corpus, so that it is
        never sampled again.  Raises CorpusExhausted if no document fits."""
        candidates = [
            i for i, doc in enumerate(self.data)
            if min_length <= len(doc["text"]) and (max_length is None or len(doc["text"]) <= max_length)
        ]
        if not candidates:
            raise CorpusExhausted(
                f"No document (left) of {min_length} to {max_length or 'any'} characters in the corpus."
            )
        idx = candidates[np.random.randint(len(candidates))]
        doc = self.data.pop(idx) if not replace else self.data[idx]
        return {k: v for k, v in doc.items() if k not in {"seg_langs", "web-register", "doc_scores"}}


def _load_json_line(line: bytes) -> Optional[dict]:
    """Parse a JSONL line as a document, tolerating invalid UTF-8 bytes (which orjson
    rejects) by decoding the line lossily.  Returns None if the line cannot be parsed
    or is not a JSON object with a ``text`` string (e.g. a stray number or string)."""
    try:
        doc = orjson.loads(line)
    except orjson.JSONDecodeError:
        try:
            doc = orjson.loads(line.decode("utf-8", errors="replace"))
        except orjson.JSONDecodeError:
            return None
    if not isinstance(doc, dict) or not isinstance(doc.get("text"), str):
        return None
    return doc


def doc_id(doc: dict) -> str:
    return doc.get("id", doc.get("u", "unknown"))


def test_doc_id(source_id: str, label: str) -> str:
    """Id of a test document derived from its source document: the last four
    characters of the source id are replaced by "-pos" or "-neg", which keeps the
    length of the id unchanged."""
    return source_id[:-4] + ("-pos" if label == POSITIVE else "-neg")


def used_source_ids(jsonl_path: str) -> set:
    """Ids of the source documents of the test documents already in a JSONL file
    (empty if the file does not exist)."""
    ids = set()
    if os.path.exists(jsonl_path):
        with open(jsonl_path, "rb") as f:
            for line in f:
                if line.strip():
                    source_id = orjson.loads(line).get("source_doc_id")
                    if source_id is not None:
                        ids.add(source_id)
    return ids


def used_padding_ids(jsonl_path: str) -> set:
    """Ids of the out-of-corpus documents already used as padding by the positive
    test documents of a JSONL file (``padding_doc_ids``; empty if the file does not
    exist)."""
    ids = set()
    if os.path.exists(jsonl_path):
        with open(jsonl_path, "rb") as f:
            for line in f:
                if line.strip():
                    ids.update(orjson.loads(line).get("padding_doc_ids") or ())
    return ids


# ============================================================ positive documents


class PositiveGenerator:
    """Generator of positive test documents: texts which do contain a segment shared
    with a corpus document, according to the oracle."""

    def __init__(
        self,
        corpus: Corpus,
        other_corpus: Optional[Corpus] = None,
        sw_threshold: float = 1000,
        target_length: int = 0,
        slack: Optional[float] = None,
        used_padding_ids: Iterable[str] = (),
    ):
        """Initialize the generator.

        Args:
            corpus: corpus the shared passages are taken from.
            other_corpus: corpus of documents *not* in the indexed corpus, used to pad
                the positives (default: corpus itself).
            sw_threshold: minimum Smith-Waterman score the edited passage must keep
                with its source.
            target_length: length (in characters) the positives are padded to (0: no
                padding).
            slack: room left for the edits: the passage is up to slack characters
                longer than sw_threshold (default: 5 % of sw_threshold).
            used_padding_ids: ids of the documents of other_corpus already used as
                padding by a previous run (see pad): they are left for last.
        """
        self.corpus = corpus
        self.other_corpus = corpus if other_corpus is None else other_corpus
        self.sw_threshold = sw_threshold
        self.target_length = target_length
        self.slack = 0.05 * sw_threshold if slack is None else slack
        if self.slack <= 0:
            raise ValueError("slack must be positive")
        # Padding documents are drawn without replacement from a shuffled pool, which
        # is refilled (with a warning) only once every document has been used: two
        # positives then share padding only when the sample is too small to avoid it.
        self._padding_pool: List[int] = []
        self._padding_passes = 0
        self._refill_padding_pool(exclude=set(used_padding_ids))
        self.dic = pyphen.Pyphen(lang="en")
        self.aligner = aligner.LocalAligner()  # case-insensitive: casing changes cost nothing
        # Edit types and their sampling weights.  Casing changes neither move the
        # oracle score nor, since the winnower casefolds, the fingerprints: they are
        # kept as a reality check but drawn no more often than any other edit.
        self.edit_functions = [
            self.add_hyphenation,
            self.change_casing,
            self.add_boilerplate_segment,
            self.switch_normalisation,
            self.change_formatting,
        ]
        self.edit_weights = np.array([1, 1, 1, 2, 2]) / 6

    def sample(self) -> Optional[dict]:
        """Generate one positive test document: a passage of a random corpus document,
        edited while keeping a Smith-Waterman score of at least sw_threshold with the
        original, then padded with text from other_corpus up to target_length.

        Each corpus document is used at most once.  Returns None (to be skipped) when
        no suitable passage is found in the sampled document, or when no edit can be
        applied to it.
        """
        doc = self.corpus.sample_doc(int(self.sw_threshold * 1.1), replace=False)
        self.aligner.cache.clear()  # see NegativeGenerator.sample
        passage = self.select_passage(doc["text"])
        if passage is None:
            print("No suitable passage found. Skipping.")
            return None
        print("Working on passage from %s of length %i" % (doc_id(doc), len(passage)), flush=True)

        edited = self.edit(passage)
        if edited is None:
            print("Could not edit passage. Skipping.")
            return None
        edited_passage, score, nb_edits = edited
        text, padding = self.pad(edited_passage)
        return {
            "id": test_doc_id(doc_id(doc), POSITIVE),
            "text": text,
            "type": POSITIVE,
            "source_doc_id": doc_id(doc),
            "source_text": doc["text"],
            "oracle_score": score,
            "fragment_length": len(passage),
            "nb_edits": nb_edits,
            **padding,
        }

    def select_passage(self, text: str) -> Optional[str]:
        """Random passage of the text of between sw_threshold + 10 and
        sw_threshold + slack characters (the slack is the room left for the edits).

        The passage starts at a sentence boundary and ends at one when possible; when
        the last sentence would make it too long, only its beginning is taken, cut at a
        clause or word boundary.  Returns None if no passage fits (text too short, or
        a word longer than the slack at the cut)."""
        min_length = self.sw_threshold + min(10.0, self.slack / 2)
        max_length = self.sw_threshold + self.slack
        sentences = split_units(text)
        # Sentences from which enough text follows (joined with single spaces)
        remaining = np.cumsum([len(s) + 1 for s in reversed(sentences)])[::-1] - 1
        starts = np.flatnonzero(remaining >= min_length)
        if len(starts) == 0:
            return None
        start = int(np.random.choice(starts))

        passage = ""
        for sentence in sentences[start:]:
            candidate = f"{passage} {sentence}" if passage else sentence
            if len(candidate) < min_length:
                passage = candidate
                continue
            if len(candidate) < max_length:
                return candidate
            # The sentence overshoots: cut it at a clause or word boundary instead
            for unit in split_units(sentence, max_unit_size=int(max_length - min_length)):
                passage = f"{passage} {unit}" if passage else unit
                if len(passage) >= min_length:
                    return passage if len(passage) < max_length else None
            return None
        return None

    def edit(self, text: str, max_attempts: int = 100) -> Optional[Tuple[str, float, int]]:
        """Apply random surface edits to the text, one at a time, until the next edit
        would bring the Smith-Waterman score with the original text below sw_threshold
        (or until max_attempts edits have been tried).

        Returns (edited text, its score, number of edits applied), or None if not a
        single edit could be applied.
        """
        source = text
        accepted: Optional[Tuple[str, float, int]] = None
        for _ in range(max_attempts):
            edit_function = self.edit_functions[np.random.choice(len(self.edit_functions), p=self.edit_weights)]
            edited = edit_function(text)
            if edited == text:
                continue
            print(".", end="", flush=True)
            score = self.aligner.get_largest_region_score(source, edited)
            if score < self.sw_threshold:
                if accepted is not None:
                    break
                continue
            nb_edits = 1 if accepted is None else accepted[2] + 1
            accepted = (edited, score, nb_edits)
            text = edited
        print("OK" if accepted else "KO", flush=True)
        return accepted

    def pad(self, text: str) -> Tuple[str, Dict[str, Any]]:
        """Pad the text up to target_length characters with passages of documents of
        other_corpus, the missing length being split at random between a part added
        before the text and a part added after it.

        Returns the padded text and a dict of the padding passages (``before`` and
        ``after`` lists of {doc_id, added} dicts, in reading order), the character
        span ``[start, end)`` of the text within the padded text (``passage_span``)
        and the ids of the padding documents (``padding_doc_ids``).
        """
        missing = max(0, self.target_length - len(text))
        before_length = int(np.random.randint(0, missing + 1))
        used: set = set()
        before = self._padding(before_length, from_end=True, used=used)
        after = self._padding(missing - before_length, from_end=False, used=used)
        parts = [p["added"] for p in before] + [text] + [p["added"] for p in after]
        start = sum(len(p["added"]) + 1 for p in before)  # the parts are joined with spaces
        return " ".join(parts), {
            "before": before,
            "after": after,
            "passage_span": [start, start + len(text)],
            "padding_doc_ids": [p["doc_id"] for p in before + after],
        }

    def _padding(self, length: int, from_end: bool, used: set) -> List[Dict[str, str]]:
        """Passages of documents of other_corpus of at least length characters in
        total (empty for a zero length): the end of a document for the part added
        before the text, the beginning of a document for the part added after it.
        The documents come from the padding pool (see __init__); ``used`` holds the
        pool indices already used for the current positive, never drawn again for it."""
        passages: List[Dict[str, str]] = []
        added = 0
        while added < length:
            doc = self._next_padding_doc(used)
            passage = doc["text"]
            if len(passage) > length - added:  # the last document: cut at a unit boundary, reaching the length
                passage = (tail_chunk if from_end else head_chunk)(passage, length - added)
            passages.append({"doc_id": doc_id(doc), "added": passage})
            added += len(passage) + 1  # the passages are joined with spaces
        return passages[::-1] if from_end else passages

    def _next_padding_doc(self, used: set) -> dict:
        """The next document of the padding pool (refilled when empty) not in ``used``,
        which it is added to."""
        if not self.other_corpus.data:
            raise CorpusExhausted("The out-of-corpus sample holds no document to pad with.")
        if len(used) >= len(self.other_corpus.data):
            raise CorpusExhausted(
                f"A single positive needs more padding than the {len(used)} documents of the out-of-corpus sample hold."
            )
        while True:
            if not self._padding_pool:
                self._refill_padding_pool(exclude=set())
            idx = self._padding_pool.pop()
            if idx not in used:
                used.add(idx)
                return self.other_corpus.data[idx]

    def _refill_padding_pool(self, exclude: set) -> None:
        """Fill the padding pool with every document of other_corpus, shuffled, leaving
        out (for a later pass) those whose id is in ``exclude``; a new pass over the
        sample, i.e. a reuse of its documents, is announced once."""
        docs = self.other_corpus.data
        indices = [i for i, doc in enumerate(docs) if doc_id(doc) not in exclude] or list(range(len(docs)))
        self._padding_pool = [indices[i] for i in np.random.permutation(len(indices))]
        self._padding_passes += 1
        if self._padding_passes > 1:
            print(
                f"Warning: all {len(docs)} documents of the out-of-corpus sample have been used as padding: "
                f"reusing them (pass {self._padding_passes}); enlarge the sample to pad without reuse.",
                flush=True,
            )

    def add_hyphenation(self, text: str, nb_to_hyphenate: int = 2) -> str:
        """Hyphenates a few words based on actual linguistic syllable boundaries."""
        words = text.split()

        # Shuffle words to avoid always picking the first eligible word
        indices = np.arange(len(words))
        np.random.shuffle(indices)

        hyphenated_words = 0
        for idx in indices:
            word = words[idx]

            # Strip punctuation for cleaner processing
            clean_word = word.strip('.,!?;:()"')
            if len(clean_word) < 5:  # Short words rarely wrap
                continue

            # Get hyphenation positions (e.g., 'hyphenation' -> 'hy-phen-ation')
            hyphenated_style = self.dic.inserted(clean_word)

            if "-" in hyphenated_style:
                # Choose a random hyphenation point provided by the dictionary
                parts = hyphenated_style.split("-")
                split_idx = np.random.randint(1, len(parts))

                head = "".join(parts[:split_idx])
                tail = "".join(parts[split_idx:])

                # Randomly decide whether to insert a newline after the hyphen to mimic line breaks in PDFs
                if random.random() > 0.5:
                    new_word = f"{head}-{tail}"
                else:
                    new_word = f"{head}-\n{tail}"

                # Replace only the specific instance of the word
                words[idx] = word.replace(clean_word, new_word)
                hyphenated_words += 1

                if hyphenated_words >= nb_to_hyphenate:
                    return " ".join(words)

        return text  # Return original if no suitable word found

    def change_casing(self, text: str, nb_to_change: int = 3) -> str:
        """Randomly changes the casing of a few words in the text: titled words are
        lower-cased, lower-case words are upper-cased or titled.  Words with no
        changeable casing (all caps, digits, mixed case) are left alone, and the text is
        returned unchanged if it has none of the former."""
        words = text.split()
        candidates = [i for i, w in enumerate(words) if w.istitle() or w.islower()]
        if not candidates:
            return text
        np.random.shuffle(candidates)
        for idx in candidates[:nb_to_change]:
            word = words[idx]
            if word.istitle():
                words[idx] = word.lower()
            elif np.random.rand() < 0.5:
                words[idx] = word.upper()
            else:
                words[idx] = word.title()
        return " ".join(words)

    def add_boilerplate_segment(self, text: str) -> str:
        """Add a short boilerplate string at a random position in the text, to mimic
        text that could have been extracted from a PDF or a crawled web page."""
        segment = np.random.choice(BOILERPLATE_SEGMENTS)
        words = text.split()
        insert_idx = np.random.randint(0, len(words) + 1)
        words.insert(insert_idx, segment)
        return " ".join(words)

    def switch_normalisation(self, text: str) -> str:
        """Switch the normalisation of one character (or short sequence of characters,
        or pair of quotes) of the text, such as a straight quote turned into a curly one,
        a hyphen into an en-dash, an accented letter into its decomposed form or an
        ampersand into an HTML entity (see NORMALISATION_SWITCHES).

        The type of switch is drawn among those applicable to the text, then the place
        where it is applied; the text is returned unchanged if there are none.
        """
        for idx in np.random.permutation(len(NORMALISATION_SWITCHES)):
            pattern, replacement = NORMALISATION_SWITCHES[idx]
            switches = []
            for match in re.finditer(pattern, text):
                switched = replacement(match) if callable(replacement) else match.expand(replacement)
                if switched != match.group():  # e.g. a letter without decomposed form
                    switches.append((match.start(), match.end(), switched))
            if switches:
                start, end, switched = switches[np.random.randint(len(switches))]
                return text[:start] + switched + text[end:]
        return text

    def change_formatting(self, text: str, max_words: int = 4, max_sentences: int = 3) -> str:
        """Add one piece of Markdown formatting at a random position in the text, to mimic
        a copy of the text extracted with its formatting.  With equal probabilities:

        - one to max_words consecutive words are emphasised, struck through, or turned
          into code or a link (INLINE_FORMATS);
        - one to max_sentences consecutive sentences are turned into a list or a
          quotation, or a single one into a heading, on their own lines (BLOCK_MARKERS).

        The text is returned unchanged if the formatting drawn has nowhere to go."""
        if np.random.rand() < 0.5:
            return self._format_sentences(text, max_sentences)

        # Runs of words separated by single spaces, with no punctuation in between, and
        # not next to a formatting character: the markers are thus always well placed.
        nb_words = np.random.randint(1, max_words + 1)
        run = rf'(?<![^\s("“‘])(?=(\w+(?: \w+){{{nb_words - 1}}})(?![^\s.,;:!?)"”’]))'
        spans = [match.span(1) for match in re.finditer(run, text)]
        if not spans:
            return text
        start, end = spans[np.random.randint(len(spans))]
        return text[:start] + np.random.choice(INLINE_FORMATS).format(text[start:end]) + text[end:]

    def _format_sentences(self, text: str, max_sentences: int) -> str:
        """Put a few consecutive sentences of the text on their own lines, after a Markdown
        marker (see change_formatting).  The first sentence is left alone, since the
        padding of the passage would precede its marker on the same line."""
        sentences = re.split(_UNIT_BOUNDARIES[0], text)
        if len(sentences) < 2:
            return text
        marker = np.random.choice(BLOCK_MARKERS)
        is_heading = marker.startswith("#")
        nb_sentences = 1 if is_heading else np.random.randint(1, min(max_sentences, len(sentences) - 1) + 1)
        start = np.random.randint(1, len(sentences) - nb_sentences + 1)
        end = start + nb_sentences
        lines = [marker.format(i=i) + sentence for i, sentence in enumerate(sentences[start:end], 1)]
        blocks = [" ".join(sentences[:start]), "\n".join(lines), " ".join(sentences[end:])]
        return "\n\n".join(block for block in blocks if block)


# ============================================================ negative documents


class Paraphraser:
    """LLM-based rewriting of chunks of text, with a prompt asking to change some of the
    words in the first rewriting round and most of them in the next ones (see
    rewrite_prompt).  Instances are callables mapping a list of chunks and the number of
    the round to the list of their rewrites, computed in a single vLLM batch."""

    def __init__(self, llm_model: str = DEFAULT_LLM, temperature: float = 1.0):
        import vllm

        # All the chunks of a document are rewritten in one batch of short sequences,
        # so we let vLLM process many sequences at once
        self.model = vllm.LLM(
            model=llm_model,
            max_num_batched_tokens=8192,
            max_model_len=3000,
            max_num_seqs=64,
            gpu_memory_utilization=0.80,
            tensor_parallel_size=1,
        )
        self.sampling_params = vllm.SamplingParams(
            temperature=temperature, top_p=0.8, top_k=50, max_tokens=600, n=1
        )

    def __call__(self, chunks: List[str], nb_round: int) -> List[str]:
        """Rewrite the chunks in the given round (counted from 1).  A chunk whose
        rewrite is implausibly short or long (a sign that the model did not follow the
        instructions) is returned unchanged."""
        if not chunks:
            return []
        conversations = [
            [{"role": "user", "content": rewrite_prompt(chunk, nb_round)}]
            for chunk in chunks
        ]
        # The outputs are returned in the same order as the inputs
        outputs = self.model.chat(
            conversations,
            self.sampling_params,
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )
        rewrites = []
        for chunk, output in zip(chunks, outputs):
            response = output.outputs[0].text.strip()
            if len(response) < len(chunk) * 0.3:
                print("WARNING: rewritten chunk is too short, keeping the original chunk.")
                rewrites.append(chunk)
            elif len(response) > len(chunk) * 2.5:
                print("WARNING: rewritten chunk is too long, keeping the original chunk.")
                rewrites.append(chunk)
            else:
                rewrites.append(response)
        return rewrites


class NegativeGenerator:
    """Generator of negative test documents: corpus documents rewritten until they no
    longer share any segment with the original, according to the oracle."""

    def __init__(
        self,
        corpus: Corpus,
        paraphrase: Callable[[List[str], int], List[str]],
        sw_threshold: float = 100,
        chunk_size: int = 300,
        max_rounds: int = 5,
    ):
        """Initialize the generator.

        Args:
            corpus: corpus the documents are taken from.
            paraphrase: function mapping a list of chunks and the number of the rewriting
                round (from 1) to the rewrites of the chunks (typically a Paraphraser,
                which rewrites more lightly in the first round).
            sw_threshold: Smith-Waterman score the rewritten document must stay below.
            chunk_size: maximum size (in characters) of the chunks that are shuffled
                and rewritten.
            max_rounds: maximum number of rewriting rounds of a document.
        """
        self.corpus = corpus
        self.paraphrase = paraphrase
        self.sw_threshold = sw_threshold
        self.chunk_size = chunk_size
        self.max_rounds = max_rounds
        self.aligner = aligner.LocalAligner()

    def sample(self) -> dict:
        """Generate one negative test document: a random corpus document rewritten (see
        rewrite) in up to max_rounds rounds, until its Smith-Waterman score with the
        original document falls below sw_threshold.

        Each corpus document is used at most once.  Raises RuntimeError if the score
        is still above the threshold after max_rounds rounds (the document is then
        skipped by the caller).
        """
        doc = self.corpus.sample_doc(replace=False)
        print("Working on document", doc_id(doc), flush=True)
        # The aligner caches every alignment it computes; a long job would otherwise
        # keep all the previous documents in memory.
        self.aligner.cache.clear()

        source = normalise_whitespace(doc["text"])
        text = source
        for nb_rounds in range(1, self.max_rounds + 1):
            text = self.rewrite(text, nb_rounds)
            score = self.aligner.get_largest_region_score(source, text)
            print("Round %i: SW score %.1f" % (nb_rounds, score), flush=True)
            if score < self.sw_threshold:
                break
        else:
            raise RuntimeError(
                "Document %s still above threshold after %i rounds, giving up."
                % (doc_id(doc), self.max_rounds)
            )

        return {
            "id": test_doc_id(doc_id(doc), NEGATIVE),
            "text": text,
            "type": NEGATIVE,
            "source_doc_id": doc_id(doc),
            "source_text": doc["text"],
            "oracle_score": score,
            "ngram_overlap": word_ngram_overlap(source, text),
            "nb_rounds": nb_rounds,
        }

    def rewrite(self, text: str, nb_round: int) -> str:
        """One rewriting round (the nb_round-th, from 1): split the text into chunks of
        at most chunk_size characters (at sentence boundaries), shuffle them, and
        rewrite each of them with the paraphrase function."""
        chunks = chunk_max(text, max_chunk_size=self.chunk_size)
        np.random.shuffle(chunks)
        print("Rewriting %i chunks" % len(chunks), flush=True)
        return normalise_whitespace(" ".join(self.paraphrase(chunks, nb_round)))


# ===================================================================== text utils

# Boundary patterns used to split a text into units, from strongest to weakest: sentence
# boundaries, then "soft" boundaries (clause punctuation, table cell separators, newlines),
# then plain whitespace. Weaker patterns are only used when the stronger ones do not yield
# enough units (e.g. for flattened tables, formulas or reference lists without sentences).
_UNIT_BOUNDARIES = [
    r"(?<=[.!?]) +",
    r"(?<=[.!?,;:|]) +|\s*\n\s*",
    r"\s+",
]


def normalise_whitespace(text: str) -> str:
    """Collapse all whitespace (including line breaks) into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def split_units(
    text: str, min_units: int = 2, max_unit_size: Optional[int] = None
) -> List[str]:
    """Split the input text into non-empty units, preferably at sentence boundaries.

    If the sentence-level split yields fewer than min_units units, or if some units are
    longer than max_unit_size (when specified), those units are further split using
    progressively weaker boundaries (clause punctuation, cell separators, whitespace).
    Units that already satisfy the constraints are left untouched, so regular prose keeps
    its sentence-level granularity.
    """
    units = [text] if text else []
    for pattern in _UNIT_BOUNDARIES:
        too_few = len(units) < min_units
        new_units = []
        for unit in units:
            oversized = max_unit_size is not None and len(unit) > max_unit_size
            if too_few or oversized:
                new_units.extend(u for u in re.split(pattern, unit) if u)
            else:
                new_units.append(unit)
        units = new_units
        if len(units) >= min_units and (
            max_unit_size is None or all(len(u) <= max_unit_size for u in units)
        ):
            break
    return units


def chunk_max(text: str, max_chunk_size: int = 300) -> List[str]:
    """Split the input text into chunks of at most max_chunk_size characters (except
    for single words longer than that), cutting at sentence boundaries when possible."""
    sentences = split_units(text, max_unit_size=max_chunk_size)
    chunks = []
    current_chunk = ""
    for sentence in sentences:
        new_chunk = current_chunk + " " + sentence if current_chunk else sentence
        if current_chunk and len(new_chunk) > max_chunk_size:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            current_chunk = new_chunk

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


def head_chunk(text: str, min_size: int) -> str:
    """The beginning of the text: its leading units (sentences when possible) up to
    the first one that brings the length to min_size characters at least (the whole
    text if it is shorter)."""
    return " ".join(_fill_units(split_units(text, max_unit_size=min_size), min_size))


def tail_chunk(text: str, min_size: int) -> str:
    """The end of the text: its trailing units (sentences when possible) up to the
    first one, counting backwards, that brings the length to min_size characters at
    least (the whole text if it is shorter)."""
    units = split_units(text, max_unit_size=min_size)
    return " ".join(reversed(_fill_units(units[::-1], min_size)))


def _fill_units(units: List[str], min_size: int) -> List[str]:
    """The leading units up to the first one that brings the joined length to
    min_size characters at least."""
    taken: List[str] = []
    size = 0
    for unit in units:
        if size >= min_size:
            break
        taken.append(unit)
        size += len(unit) + (1 if size else 0)
    return taken


def word_ngram_overlap(source_text: str, edited_text: str, n: int = 5) -> float:
    """Fraction of the word n-grams of the edited text which also occur in the source
    text (0 if the edited text has fewer than n words). This is a cheap diagnostic of
    how much of the original wording a negative test document retains, independently
    of the oracle alignment score."""
    source_words = source_text.split()
    edited_words = edited_text.split()
    if len(edited_words) < n:
        return 0.0
    source_ngrams = {
        tuple(source_words[i : i + n]) for i in range(len(source_words) - n + 1)
    }
    edited_ngrams = [
        tuple(edited_words[i : i + n]) for i in range(len(edited_words) - n + 1)
    ]
    return sum(1 for ng in edited_ngrams if ng in source_ngrams) / len(edited_ngrams)


# ===================================================================== pipeline
#
# Building the test documents goes through four steps, each writing one JSONL file:
#
#   sample_corpus          corpus file(s) ---------------> corpus_sample.jsonl
#   generate_negatives     corpus_sample ----------------> negatives.jsonl
#   generate_positives     corpus_sample + out-of-corpus -> positives.jsonl
#   merge_test_documents   positives + negatives --------> test_documents.jsonl
#
# build_test_documents chains them.  The generation steps append to their output file
# under a file lock and stop once it holds nb_docs lines, so that several jobs can
# fill the same file concurrently and an interrupted run can simply be restarted.

CORPUS_SUFFIXES = (".jsonl", ".jsonl.gz", ".jsonl.zst")

# Fields of the generated test documents that are only useful for debugging and are
# dropped from the merged file unless requested.  The span of the passage of a
# positive (``passage_span``) and the ids of its padding documents
# (``padding_doc_ids``) are small and kept: the evaluation needs the span.
BULKY_FIELDS = ("source_text", "before", "after")


def _list_corpus_files(corpus: Union[str, Iterable[str]]) -> List[str]:
    """Resolve a corpus specification (a corpus file, a directory of corpus files, or
    a collection of files and directories) to a sorted list of corpus files."""
    if isinstance(corpus, str):
        corpus = [corpus]
    files: List[str] = []
    for entry in corpus:
        if os.path.isdir(entry):
            found = utils.get_filtered_files(entry, file_suffixes=CORPUS_SUFFIXES)
            if not found:
                raise ValueError(f"No {'/'.join(CORPUS_SUFFIXES)} files in {entry}")
            files.extend(found)
        elif os.path.isfile(entry):
            if not entry.endswith(CORPUS_SUFFIXES):
                raise ValueError(f"Unsupported corpus file format: {entry}")
            files.append(entry)
        else:
            raise FileNotFoundError(entry)
    return sorted(dict.fromkeys(files))


def _stream_corpus_file(corpus_file: str, **kwargs) -> Iterable[dict]:
    if corpus_file.endswith(".zst"):
        return utils.stream_json_zst(corpus_file, **kwargs)
    return utils.stream_jsonl(corpus_file, **kwargs)


def count_lines(path: str) -> int:
    """Number of non-empty lines of a file (0 if it does not exist)."""
    if not os.path.exists(path):
        return 0
    with open(path, "rb") as f:
        return sum(1 for line in f if line.strip())


def median_text_length(jsonl_path: str) -> int:
    """Median length (in characters) of the ``text`` field of the documents of a JSONL
    file, typically used to pad the positives to the length of the negatives."""
    lengths = []
    with open(jsonl_path, "rb") as f:
        for line in f:
            if line.strip():
                lengths.append(len(orjson.loads(line)["text"]))
    if not lengths:
        raise ValueError(f"{jsonl_path} is empty")
    return int(np.median(lengths))


def _append_until(
    output_path: str,
    nb_docs: Optional[int],
    make_doc: Callable[[], Optional[dict]],
    overwrite: bool = False,
    stop: Optional[Callable[[], bool]] = None,
) -> str:
    """Call make_doc repeatedly and append its results to output_path (one JSON
    object per line) until the file holds at least nb_docs lines.

    The file may already contain documents (from a previous or a concurrent job): the
    line count is taken under a file lock after every write, so several processes can
    safely fill the same file.  A document whose ``source_doc_id`` is already in the
    file (a concurrent job drew the same source document) is dropped, so that the ids
    of the test documents stay unique.  With nb_docs=None, the loop runs until the
    process is killed.  Documents returned as None are skipped, and exceptions raised
    by make_doc are logged and skipped so that a single pathological document does
    not bring down a long job, except CorpusExhausted which ends the loop (with a
    warning if the file is still short).  The loop also ends, before each write, when
    the optional stop condition holds (e.g. another job has already produced the
    final file and deleted the intermediate ones).  Returns output_path.
    """
    if overwrite and os.path.exists(output_path):
        os.remove(output_path)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    lock = filelock.FileLock(f"{output_path}.lock")

    with lock:
        nb_done = count_lines(output_path)
    if nb_docs is not None and nb_done >= nb_docs:
        print(f"{output_path} already holds {nb_done} test documents, nothing to do")
        return output_path

    print(f"Appending test documents to {output_path} ({nb_done} present)", flush=True)
    while True:
        try:
            doc = make_doc()
        except CorpusExhausted as e:
            print(f"WARNING: stopping at {nb_done} test documents, {e}", flush=True)
            return output_path
        except Exception as e:
            print(f"Error while generating test document, skipping: {e}", flush=True)
            continue
        if doc is None:
            continue
        if stop is not None and stop():
            print(f"Stop condition met, no longer appending to {output_path}", flush=True)
            return output_path
        with lock:
            source_id = doc.get("source_doc_id")
            if source_id is not None and source_id in used_source_ids(output_path):
                print(f"Source document {source_id} already used by another job, skipping", flush=True)
                continue
            with open(output_path, "ab") as f:
                f.write(orjson.dumps(doc))
                f.write(b"\n")
            nb_done = count_lines(output_path)
        print(f"DONE ({nb_done} test documents in {output_path})", flush=True)
        if nb_docs is not None and nb_done >= nb_docs:
            print(f"Reached {nb_docs} test documents in {output_path}")
            return output_path


def sample_corpus(
    corpus: Union[str, Iterable[str]],
    nb_docs: int,
    output_path: str,
    skip_prob: float = 0.9,
    min_length: int = 3_000,
    max_length: Optional[int] = 50_000,
) -> str:
    """Step 1: write nb_docs documents of a corpus to output_path (JSONL, one document
    per line, with normalised ``id`` and ``text`` fields).

    The corpus files are too large for true random sampling, so each file is read from
    the start with a high skip probability and left as soon as its share (nb_docs split
    evenly over the files) has been collected.  The sample is thus drawn from roughly
    the first share/(1-skip_prob) documents of every file.

    If a file is read to the end before its share is collected, the shortfall is
    redistributed to the other files.  If all files are exhausted, the corpus is read
    again (without replacement, i.e. leaving out the documents already sampled) with a
    skip probability lowered according to the estimated number of eligible documents
    left, until nb_docs documents have been sampled or the whole corpus has been used.

    Args:
        corpus: a corpus file (.jsonl, .jsonl.gz or .jsonl.zst), a directory of such
            files, or a collection of files and directories.
        nb_docs: number of documents to sample.
        output_path: destination JSONL file (overwritten).
        skip_prob: probability of skipping a document while reading the corpus.
        min_length, max_length: length bounds (in characters) of the sampled documents
            (the positives need documents somewhat longer than their SW threshold).

    Returns: output_path.
    """
    if nb_docs <= 0:
        raise ValueError("nb_docs must be positive")
    if not 0.0 <= skip_prob < 1.0:
        raise ValueError("skip_prob must be in [0, 1)")
    corpus_files = _list_corpus_files(corpus)
    for corpus_file in corpus_files:
        print(f"Sampling from {corpus_file}", flush=True)

    # Written to a temporary file first, so that a job reading output_path never
    # sees a partial sample (e.g. after a crash, or from a concurrent job)
    count = 0
    seen_ids: set = set()
    progress_bar = tqdm.tqdm(total=nb_docs, desc="Sampling documents", unit="doc")
    with open(f"{output_path}.tmp", "w", encoding="utf-8") as f:

        def write(doc: dict) -> None:
            f.write(orjson.dumps(doc).decode("utf-8"))
            f.write("\n")
            seen_ids.add(doc["id"])
            progress_bar.update(1)

        pass_skip_prob = skip_prob
        first_pass_count = None
        while count < nb_docs:
            nb_new = _sampling_pass(
                corpus_files,
                nb_docs - count,
                skip_prob=pass_skip_prob,
                min_length=min_length,
                max_length=max_length,
                seen_ids=seen_ids,
                write=write,
            )
            count += nb_new
            if first_pass_count is None:
                first_pass_count = nb_new
            if count >= nb_docs:
                break
            # The pass stopped short, so every file was read to the end
            if pass_skip_prob == 0.0:
                break
            # Estimate the number of eligible documents left (the first pass kept a
            # fraction 1-skip_prob of them) and lower the skip probability so that the
            # next pass is expected to yield 1.5x the shortfall, halving it at least
            nb_eligible = first_pass_count / (1.0 - skip_prob)
            nb_left = max(nb_eligible - count, 1.0)
            keep_rate = min(1.0, 1.5 * (nb_docs - count) / nb_left)
            pass_skip_prob = min(1.0 - keep_rate, pass_skip_prob / 2) if nb_new > 0 else 0.0
            print(
                f"Corpus exhausted after {count:,} documents: reading it again with "
                f"skip probability {pass_skip_prob:.3f} (≈{nb_left:,.0f} eligible "
                "documents left)",
                flush=True,
            )
    progress_bar.close()
    os.replace(f"{output_path}.tmp", output_path)
    if count < nb_docs:
        print(
            f"WARNING: only {count:,} of the requested {nb_docs:,} documents could be "
            "sampled (the corpus has no more documents within the length bounds)"
        )
    print(f"Wrote {count:,} documents to {output_path}")
    return output_path


def sample_out_of_corpus(
    corpus_file: Union[str, Iterable[str]],
    sample_file: str,
    nb_samples: int,
    skip_prob: float = 0.99,
    min_length: int = 200,
    max_length: Optional[int] = None,
) -> str:
    """Write nb_samples documents of a corpus that is *not* indexed (another crawl,
    another language variant...) to sample_file: the out-of-corpus sample padding the
    positives.  The more texts in it, the less often a text pads several positives
    (each reuse creates spurious matches between test documents).

    As for :func:`sample_corpus`, which it calls, this is no true random sampling:
    each file is read from the start skipping most documents (skip_prob), and read
    again, leaving out the documents already sampled, until nb_samples are reached.
    Any text length is welcome for padding, hence the loose length bounds.

    Returns: sample_file.
    """
    return sample_corpus(
        corpus_file, nb_samples, sample_file, skip_prob=skip_prob, min_length=min_length, max_length=max_length
    )


def _sampling_pass(
    corpus_files: List[str],
    nb_docs: int,
    skip_prob: float,
    min_length: int,
    max_length: Optional[int],
    seen_ids: set,
    write: Callable[[dict], None],
) -> int:
    """One pass over the corpus files, sampling up to nb_docs documents not in seen_ids
    and passing each of them to write.  The quota is spread evenly over the files; the
    shortfall of a file read to the end is redistributed to the files still open.
    Returns the number of documents sampled; it is lower than nb_docs only if every
    file was read to the end."""
    streams = [
        _stream_corpus_file(
            corpus_file, skip_prob=skip_prob, min_length=min_length, max_length=max_length
        )
        for corpus_file in corpus_files
    ]
    exhausted = [False] * len(streams)
    total = 0
    try:
        while total < nb_docs:
            active = [i for i in range(len(streams)) if not exhausted[i]]
            if not active:
                break
            base, extra = divmod(nb_docs - total, len(active))
            for rank, i in enumerate(active):
                quota = base + (1 if rank < extra else 0)
                taken = 0
                while taken < quota:
                    doc = next(streams[i], None)
                    if doc is None:
                        exhausted[i] = True
                        print(f"Read {corpus_files[i]} to the end", flush=True)
                        break
                    if doc["id"] in seen_ids:
                        continue
                    write(doc)
                    taken += 1
                total += taken
    finally:
        for stream in streams:
            stream.close()
    return total

def generate_negatives(
    corpus_sample: str,
    output_path: str,
    nb_docs: Optional[int] = 1000,
    sw_threshold: float = 100,
    llm_model: str = DEFAULT_LLM,
    max_rounds: int = 5,
    overwrite: bool = False,
    stop: Optional[Callable[[], bool]] = None,
) -> str:
    """Step 2: generate negative test documents from the documents of corpus_sample
    and append them to output_path until it holds nb_docs lines.

    Each negative is a document of the sample whose chunks are shuffled and rewritten
    by the LLM (see NegativeGenerator), lightly in a first round, then more thoroughly
    in as many further rounds as needed for its largest Smith-Waterman alignment with
    the original to fall below sw_threshold.  Documents already used as sources in
    output_path are not used again.

    Args:
        corpus_sample: JSONL file of corpus documents (see sample_corpus).
        output_path: destination JSONL file, appended to (see _append_until).
        nb_docs: number of lines output_path should hold at the end (None: run until
            killed).
        sw_threshold: Smith-Waterman score the negatives must stay below.
        llm_model: LLM used for the rewriting (see Paraphraser).
        max_rounds: maximum number of rewriting rounds of a document.
        overwrite: delete output_path first instead of appending to it.
        stop: optional condition ending the generation early (see _append_until).

    Each line has the fields ``id``, ``text``, ``type`` ("negative"),
    ``source_doc_id``, ``source_text``, ``oracle_score``, ``ngram_overlap`` and
    ``nb_rounds``.  Returns output_path.
    """
    if nb_docs is not None and not overwrite and count_lines(output_path) >= nb_docs:
        print(f"{output_path} already holds {nb_docs} test documents, nothing to do")
        return output_path

    generator = NegativeGenerator(
        Corpus(corpus_sample, exclude_ids=() if overwrite else used_source_ids(output_path)),
        paraphrase=Paraphraser(llm_model),
        sw_threshold=sw_threshold,
        max_rounds=max_rounds,
    )
    return _append_until(output_path, nb_docs, generator.sample, overwrite, stop)


def generate_positives(
    corpus_sample: str,
    out_of_corpus_sample: str,
    output_path: str,
    nb_docs: Optional[int] = 1000,
    sw_threshold: float = 1000,
    target_length: Union[int, str, None] = None,
    overwrite: bool = False,
    stop: Optional[Callable[[], bool]] = None,
) -> str:
    """Step 3: generate positive test documents from the documents of corpus_sample
    and append them to output_path until it holds nb_docs lines.

    Each positive is a passage of a document of the sample, edited (hyphenation,
    casing, boilerplate, unicode normalisation, see PositiveGenerator) while still
    sharing a segment of Smith-Waterman score at least sw_threshold with the original,
    then padded with texts of out_of_corpus_sample up to target_length.  Documents
    already used as sources in output_path are not used again.  Padding documents
    are used once each (those already used in output_path last) for as long as the
    sample lasts: to pad nb_docs positives without any reuse it must hold about
    ``nb_docs * (target_length - sw_threshold)`` characters (a warning is printed when
    it is exhausted and documents are reused; concurrent jobs appending to the same
    file do not coordinate their padding, so run this step as a single job).

    Args:
        corpus_sample: JSONL file of corpus documents (see sample_corpus).
        out_of_corpus_sample: JSONL file of documents that are *not* in the indexed
            corpus, used for padding.
        output_path: destination JSONL file, appended to (see _append_until).
        nb_docs: number of lines output_path should hold at the end (None: run until
            killed).
        sw_threshold: minimum Smith-Waterman score of the shared segment.
        target_length: length (in characters) the positives are padded to.  An int is
            used as is; a path to a JSONL file of test documents (typically the
            negatives) means "the median text length of that file", so that the
            positives have the same length as the negatives; None disables padding.
        overwrite: delete output_path first instead of appending to it.
        stop: optional condition ending the generation early (see _append_until).

    Each line has the fields ``id``, ``text``, ``type`` ("positive"),
    ``source_doc_id``, ``source_text``, ``oracle_score``, ``fragment_length``,
    ``nb_edits``, the character span ``passage_span`` ``[start, end)`` of the edited
    passage in ``text``, the ids of the padding documents ``padding_doc_ids`` and the
    padding passages in ``before`` / ``after``.  Returns output_path.
    """
    if nb_docs is not None and not overwrite and count_lines(output_path) >= nb_docs:
        print(f"{output_path} already holds {nb_docs} test documents, nothing to do")
        return output_path

    if isinstance(target_length, str):
        target_length = median_text_length(target_length)
        print(f"Target length of the positives (median of the negatives): {target_length}")
    elif target_length is None:
        target_length = 0

    generator = PositiveGenerator(
        corpus=Corpus(corpus_sample, exclude_ids=() if overwrite else used_source_ids(output_path)),
        other_corpus=Corpus(out_of_corpus_sample),
        sw_threshold=sw_threshold,
        target_length=target_length,
        used_padding_ids=() if overwrite else used_padding_ids(output_path),
    )
    return _append_until(output_path, nb_docs, generator.sample, overwrite, stop)


def merge_test_documents(
    positives_path: str,
    negatives_path: str,
    output_path: str,
    nb_docs: int,
    seed: Optional[int] = None,
    keep_source_texts: bool = False,
) -> str:
    """Step 4: write a shuffled file of nb_docs test documents, half positives and
    half negatives, drawn from the two JSONL files.

    The documents are drawn without replacement (an error is raised when a file is
    too short, since the ids of the test documents must be unique).  Their ``type``
    is set from the file they come from, and the bulky debugging fields (source_text,
    before, after) are dropped unless keep_source_texts is True (the ``passage_span``
    and ``padding_doc_ids`` of the positives are kept).  The file is written
    under a lock, and left untouched if it already holds nb_docs documents (several
    jobs building the same test documents all end with this step).

    Args:
        positives_path: JSONL file of positive test documents (see generate_positives).
        negatives_path: JSONL file of negative test documents (see generate_negatives).
        output_path: destination JSONL file of the test documents.
        nb_docs: total number of test documents; with an odd number, the extra
            document is a positive.
        seed: optional random seed for reproducibility.
        keep_source_texts: whether to keep the bulky debugging fields.

    Returns: output_path.
    """
    nb_neg = nb_docs // 2
    nb_pos = nb_docs - nb_neg
    with filelock.FileLock(f"{output_path}.lock"):
        if count_lines(output_path) >= nb_docs:
            print(f"{output_path} already holds {nb_docs} test documents, nothing to do")
            return output_path
        rng = random.Random(seed)
        docs = _draw_documents(positives_path, nb_pos, POSITIVE, rng, keep_source_texts)
        docs += _draw_documents(negatives_path, nb_neg, NEGATIVE, rng, keep_source_texts)
        rng.shuffle(docs)
        with open(f"{output_path}.tmp", "wb") as f:
            for doc in docs:
                f.write(orjson.dumps(doc))
                f.write(b"\n")
        os.replace(f"{output_path}.tmp", output_path)
    print(f"Wrote {nb_pos} positives and {nb_neg} negatives to {output_path}")
    return output_path


def _draw_documents(
    path: str, n: int, label: str, rng: random.Random, keep_source_texts: bool
) -> List[dict]:
    with open(path, "rb") as f:
        lines = [line for line in f if line.strip()]
    if not lines:
        raise ValueError(f"{path} is empty")
    if n > len(lines):
        raise ValueError(f"{path} has only {len(lines)} test documents but {n} requested")
    docs = []
    for line in rng.sample(lines, n):
        doc = orjson.loads(line)
        if not keep_source_texts:
            doc = {k: v for k, v in doc.items() if k not in BULKY_FIELDS}
        doc["type"] = label
        if label == POSITIVE and doc.get("source_doc_id") is None:
            raise ValueError(f"positive test document in {path} lacks a 'source_doc_id'")
        docs.append(doc)
    return docs
