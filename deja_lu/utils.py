"""Utility functions for handling JSONL, JSONL.GZ and JSONL.ZST corpus files.

Compressed corpus files are expected in the seekable layouts of ``seekable.py``,
which let :func:`read_lines_at` (hence ``ForwardIndex.retrieve_doc``) reach a line
at a known decompressed offset by decompressing one block; plain compressed files
are still read, forwards only.
"""

import ast
import io
import json
import os
import random
import re
import sys
import unicodedata
import uuid
import multiprocessing as mp
from tqdm import tqdm

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

try:
    import resource  # not available on Windows
except ImportError:
    resource = None  # type: ignore[assignment]
from typing import IO, Any, Dict, Generator, Iterable, Iterator, List, Optional, Sequence, Tuple

import orjson

from .seekable import SeekableReader, open_forward, read_up_to, seekable_format

# Common field names for text and ID in JSON objects
COMMON_TEXT_FIELDS = ["text", "content", "document", "report"]
COMMON_ID_FIELDS = ["id", "doc_id", "document_id", "report_id", "text_id", "title"]

# Key under which json_line_reader(with_locations=True) attaches the location of
# a document's JSONL line to the document: (byte offset, byte length) in the
# decompressed corpus file, the length excluding the line terminator.
LOCATION_KEY = "_location"

# The tokenisation the fingerprints are computed on (``winnower.TOKENIZATION``).
# A word: a run of word characters, possibly joined by apostrophes or hyphens
# (it's, e-post, Nord-Norge).  Any other character separates words, so that text
# whose whitespace was lost at a block boundary ("end.Next") is still split.
# Combining marks are word characters here, which ``\w`` does not grant them: a
# decomposed accent (``e`` + U+0301) must stay in its word for NFKC to recompose it.
_COMBINING = "\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f"
WORD = re.compile(rf"[\w{_COMBINING}]+(?:['’\-][\w{_COMBINING}]+)*")


def normalize_token(token: str) -> str:
    """The canonical form of a token: NFKC-normalised, casefolded, with the
    typographic apostrophe folded into the ASCII one."""
    return unicodedata.normalize("NFKC", token).casefold().replace("’", "'")


def avg_chars_per_word(texts: Iterable[str]) -> float:
    """Average number of characters per word (a ``WORD`` match) of the texts: their
    total length over their total number of words, so that spaces and punctuation
    count towards the words.  ``ValueError`` if the texts hold no word."""
    nb_chars = nb_words = 0
    for text in texts:
        nb_chars += len(text)
        nb_words += sum(1 for _ in WORD.finditer(text))
    if nb_words == 0:
        raise ValueError("the texts hold no word")
    return nb_chars / nb_words


def generate_batches(
    data_stream: Any, stop_after: Optional[int], batch_size: int = 256
) -> Iterator[List[Tuple[str, str]]]:
    """Yield batches of (doc_id, text) tuples from the data_stream."""

    batch: Dict[str, str] = {}
    for i, item in enumerate(data_stream):
        if stop_after is not None and i >= stop_after:
            break
        item = normalise_json(item)
        batch[item["id"]] = item["text"]
        if len(batch) >= batch_size:
            yield batch
            batch = {}
    if batch:
        yield batch


def open_decompressed(file_path: str) -> IO[bytes]:
    """A binary, read-only, seekable view of the decompressed contents of a .zst,
    .gz or uncompressed file (the stream in which :func:`stream_lines` yields lines
    and in which document locations are expressed).  Seeking is a block
    decompression in a seekable file, a forward decompression in a plain compressed
    one (which cannot seek backwards)."""
    kind = seekable_format(file_path)
    if kind in ("zst", "gz"):
        return SeekableReader(file_path, kind)
    return open_forward(file_path)


def stream_lines(file_path: str) -> Iterator[bytes]:
    """Yield raw (bytes) lines from a .zst, .gz or uncompressed file."""
    with open_decompressed(file_path) as f:
        if isinstance(f, io.BufferedIOBase):  # plain and gzip files read lines themselves
            yield from f
        else:
            yield from io.BufferedReader(f, buffer_size=1 << 20)


def stream_jsonl(
    file_path: str,
    min_length: Optional[int] = None,
    skip_prob: float = 0.0,
    max_length: Optional[int] = None,
    max_nb: Optional[int] = None,
    with_locations: bool = False,
):
    """Stream JSON objects from a .jsonl, .jsonl.gz or .jsonl.zst file, yielding one
    JSON object at a time (see :func:`json_line_reader` for the arguments)."""
    yield from json_line_reader(
        stream_lines(file_path),
        min_length=min_length,
        skip_prob=skip_prob,
        max_length=max_length,
        max_nb=max_nb,
        with_locations=with_locations,
    )


stream_json_zst = stream_jsonl  # kept for backwards compatibility


def json_line_reader(
    line_iterator,
    min_length: Optional[int] = None,
    skip_prob: float = 0.0,
    max_length: Optional[int] = None,
    max_nb: Optional[int] = None,
    with_locations: bool = False,
) -> Generator[Dict, None, None]:
    """Read lines (str or bytes) from a stream, parse them as JSON, and yield valid
    JSON objects based on specified criteria such as minimum and maximum length, and
    skipping with a certain probability.

    Only the first document with a given ID is yielded; later repeats of the same ID
    are skipped with a warning (some crawled corpora contain the same page several
    times).

    With ``with_locations``, every yielded document gets a ``LOCATION_KEY`` entry
    ``(offset, length)``: where its line is in the stream, counted over all lines
    read (including the skipped ones), the length excluding the line terminator.
    The lines must then be bytes for the figures to be byte offsets."""
    nb_read = 0
    nb_skipped = 0
    nb_duplicates = 0
    processed_ids = set()
    offset = 0
    for line_nr, line in enumerate(line_iterator, start=1):
        start, offset = offset, offset + len(line)
        if line.strip():  # Skip empty lines
            # Parse each line as a JSON object
            if random.random() < skip_prob:
                nb_skipped += 1
                continue
            data = json.loads(line)
            data = normalise_json(data)
            if with_locations:
                data[LOCATION_KEY] = (start, len(line.rstrip(b"\r\n" if isinstance(line, bytes) else "\r\n")))

            if data["id"] in processed_ids:
                nb_duplicates += 1
                print(
                    f"Warning: duplicate document ID {data['id']} "
                    f"at line {line_nr:,}, skipping",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            processed_ids.add(data["id"])

            if (min_length is not None and len(data["text"]) < min_length) or (max_length is not None and len(data["text"]) > max_length):
                nb_skipped += 1
                continue
            words = set(data["text"].split())

            yield data
            nb_read += 1
            if max_nb is not None and nb_read >= max_nb:
                break
    print("Nb documents: %i kept, %i skipped, %i duplicates"
        % (nb_read, nb_skipped, nb_duplicates)
    )


def normalise_json(
    data: dict, text_field: Optional[str] = None, id_field: Optional[str] = None, all_fields: bool = False
):
    """Normalise a JSON object to ensure it has the required fields and remove any
    unnecessary fields. The function checks for the presence of specified text and ID
    fields, and if they are not provided, it attempts to find common alternatives. It also
    removes any fields that are not relevant for further processing, unless
    ``all_fields`` is set."""

    if text_field is not None and text_field not in data:
        raise ValueError(f"Missing required field '{text_field}' in JSON object")
    if id_field is not None and id_field not in data:
        raise ValueError(f"Missing required field '{id_field}' in JSON object")
    if text_field is None:
        for field in COMMON_TEXT_FIELDS:
            if field in data:
                text_field = field
                break
        else:
            raise ValueError(
                "JSON object does not contain a recognized text field. Please specify the text_field parameter."
            )
    if id_field is None:
        for field in COMMON_ID_FIELDS:
            if field in data:
                id_field = field
                break
        else:
            print("No id or doc_id field found in JSON object; creating a random ID")
            data["id"] = str(uuid.uuid4())

    if text_field != "text":
        data["text"] = data[text_field]
        del data[text_field]
    if id_field != "id":
        data["id"] = data[id_field]
        del data[id_field]

    if all_fields:
        return data
    data = {
        k: v
        for k, v in data.items()
        if k not in {"seg_langs", "web-register", "doc_scores"}
    }

    return data


def stream_to_file(
    input_data_file: str,
    output_file: str,
    skip_prob: float = 0.0,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
    cutoff: Optional[int] = None,
):
    """Stream JSON objects from an input file and write them to an output file,
    optionally skipping some objects based on a specified probability and stopping after
    a certain number of objects.

    Args:
        input_data_file (str): Path to the input .jsonl, .jsonl.gz, or .jsonl.zst file to read from.
        output_file (str): Path to the output .jsonl file to write the streamed JSON objects to.
        skip_prob (float, optional): Probability of skipping a JSON object while streaming.
        Defaults to 0.0 (no skipping).
        min_length (int, optional): Minimum text lengths to include. Defaults to None.
        max_length (int, optional): Maximum text lengths to include. Defaults to None.
        cutoff (Optional[int], optional): Maximum number of JSON objects to write to the output file.
        If None, all objects will be written. Defaults to None.

    """
    if not input_data_file.endswith((".jsonl", ".jsonl.gz", ".jsonl.zst")):
        raise ValueError(
            "Unsupported file format. Please provide a .jsonl, .jsonl.gz, or .jsonl.zst file."
        )
    stream = stream_jsonl(
        input_data_file,
        skip_prob=skip_prob,
        min_length=min_length,
        max_length=max_length,
    )
    count = 0
    with open(output_file, "w") as f:
        for input_doc in stream:
            f.write(orjson.dumps(input_doc).decode("utf-8"))
            f.write("\n")
            count += 1
            if cutoff is not None and count >= cutoff:
                break


def get_filtered_files(
    dir: str, file_prefixes: Iterable[str] = (), file_suffixes: Iterable[str] = ()
) -> List[str]:
    """Return the sorted full paths of the entries of dir (files and directories)
    whose name starts with at least one of file_prefixes and ends with at least one
    of file_suffixes.  An empty prefix or suffix collection imposes no constraint on
    that side, so get_filtered_files(dir) lists the whole directory.  Returns an
    empty list when nothing matches."""
    prefixes = tuple(file_prefixes)
    suffixes = tuple(file_suffixes)
    return sorted(
        os.path.join(dir, name)
        for name in os.listdir(dir)
        if (not prefixes or name.startswith(prefixes))
        and (not suffixes or name.endswith(suffixes))
    )

def find_doc(doc_id: str, file_or_directory: str, n_workers=None):
    """Search all .jsonl.zst files in directory in parallel and return the doc with doc_id.

    Returns None if no document has that id.
    """
    if not os.path.exists(file_or_directory):
        raise ValueError(f"File or directory '{file_or_directory}' does not exist.")
    elif os.path.isdir(file_or_directory):
        files = sorted(
          os.path.join(file_or_directory, f) for f in os.listdir(file_or_directory) if f.endswith(".jsonl.zst") or f.endswith(".jsonl.gz")
      )
    elif file_or_directory.endswith(".jsonl.zst") or file_or_directory.endswith(".jsonl.gz"):
        files = [file_or_directory]
    else:
        raise ValueError(f"File or directory '{file_or_directory}' is not a supported format.")

    n_workers = n_workers or min(len(files), len(os.sched_getaffinity(0)))
    ctx = mp.get_context("fork")
    with ctx.Manager() as manager, ProcessPoolExecutor(n_workers, mp_context=ctx) as ex:
        stop = manager.Event()
        counts = manager.dict()  # path -> nb of lines read so far
        pending = {ex.submit(_search_file, p, doc_id, stop, counts) for p in files}
        with tqdm(unit=" lines", unit_scale=True) as bar:
            while pending:
                done, pending = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                bar.n = sum(counts.values())
                bar.set_postfix(files_left=len(pending))
                for fut in done:
                    doc = fut.result()
                    if doc is not None:
                        stop.set()
                        for f in pending:
                            f.cancel()
                        return doc
    return None

def _search_file(path, doc_id: str, stop, counts):
    """Scan one .jsonl.zst/.jsonl.gz file for doc_id; give up early if `stop` is set."""
    needle = str(doc_id).encode()
    for i, line in enumerate(stream_lines(path)):
        if needle in line:
            doc = orjson.loads(line)
            if str(doc["id"]) == doc_id:
                stop.set()
                return doc
        if i % 100_000 == 0:
            counts[path] = i
            if stop.is_set():
                return None
    return None

def parse_overrides(args: Iterable[str]) -> Dict[str, Any]:
    """Keyword arguments from command-line words: ``key=value`` with the value parsed as a
    Python literal when possible (else kept as a string), and a bare ``key`` meaning True,
    e.g. ['fresh', 'min_votes=3', 'seeds=all'] -> {'fresh': True, 'min_votes': 3, 'seeds': 'all'}.
    """
    overrides: Dict[str, Any] = {}
    for arg in args:
        key, sep, value = arg.partition("=")
        if not sep:
            overrides[key] = True
            continue
        try:
            overrides[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            overrides[key] = value
    return overrides


_ID_FIELD = re.compile(rb'"id"\s*:\s*"([^"]*)"')  # the id field of a JSON line, found without parsing it


def collect_texts(doc_ids: Iterable[str], corpus_files: Iterable[str], verbose: bool = False) -> Dict[str, str]:
    """The texts of the documents ``doc_ids`` found in the corpus files (.jsonl,
    .jsonl.gz or .jsonl.zst), from one streaming pass that stops as soon as all are
    found.  Lines are parsed only when their ``"id"`` field is wanted, so the pass
    costs little more than decompressing the files.  Documents not found are absent
    from the result."""
    wanted = {str(d) for d in doc_ids}
    needles = {d.encode("utf-8") for d in wanted}
    texts: Dict[str, str] = {}
    for path in corpus_files:
        if len(texts) == len(wanted):
            break
        if verbose:
            print(f"Scanning {path} for {len(wanted) - len(texts)} document(s)...", file=sys.stderr, flush=True)
        for line in stream_lines(path):
            match = _ID_FIELD.search(line)
            if match is None or match.group(1) not in needles:
                continue
            doc = normalise_json(orjson.loads(line))
            name = str(doc["id"])
            if name in wanted and name not in texts:
                texts[name] = doc["text"]
                if len(texts) == len(wanted):
                    break
    return texts


def read_lines_at(file_path: str, locations: Sequence[Tuple[int, int]]) -> List[bytes]:
    """The lines at the given ``(byte offset, byte length)`` locations of the
    decompressed contents of a .jsonl, .jsonl.gz or .jsonl.zst file (as recorded by
    ``json_line_reader(with_locations=True)``), in the order given.  The reads are
    made in offset order: direct seeks in an uncompressed file, one block
    decompression per line in a seekable compressed file (see the module
    docstring), and a single forward pass in a compressed file that is not
    seekable."""
    if not locations:
        return []
    distinct = sorted(set(map(tuple, locations)))  # each line read once, in offset order
    lines: Dict[Tuple[int, int], bytes] = {}
    with open_decompressed(file_path) as f:
        for offset, length in distinct:
            f.seek(offset)
            line = read_up_to(f, length)
            if len(line) < length:
                raise ValueError(f"{file_path} ends before byte {offset + length:,}: not the file the location refers to?")
            lines[(offset, length)] = line
    return [lines[tuple(location)] for location in locations]



# ---------------------------------------------------------------------------
# Exact bounds of a shared passage
# ---------------------------------------------------------------------------


def exact_bounds(
    text1: str, text2: str, start1: int, end1: int, start2: int, end2: int, window: int = 1024
) -> Tuple[int, int, int, int]:
    """Exact character span, in two texts, of a passage the index located in both
    (see ``comparators.CHAIN_DTYPE``): ``start`` is the first character of the
    first matched k-gram and ``end - 1`` that of the last one, the same words in
    the two texts.  Both spans are extended outward from these anchors one token at
    a time, in lock-step in the two texts, as long as the tokens agree
    (:func:`normalize_token`: differences of case, punctuation and spacing do
    not count, as they do not for the fingerprints), and stop at the first token
    that differs or at the edge of a text.  Returns ``(start1, end1, start2,
    end2)``, the ends exclusive; a start never moves forward, an end never back
    (anchors that do not agree, e.g. after a hash collision, leave them as given).

    Forward, the tokens are read lazily from the anchor; backward, by windows of
    ``window`` characters before the start, doubled when the match reaches the
    window's edge (a word the edge may have cut is not trusted).  The cost is that
    of the extension, not of the texts.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    # Forward: from the first token of the last matched k-gram.
    for m1, m2 in zip(WORD.finditer(text1, max(end1 - 1, 0)), WORD.finditer(text2, max(end2 - 1, 0))):
        if normalize_token(m1.group()) != normalize_token(m2.group()):
            break
        end1, end2 = m1.end(), m2.end()
    # Backward: from the first token of the first matched k-gram.
    while start1 > 0 and start2 > 0:
        lo1, lo2 = max(0, start1 - window), max(0, start2 - window)
        before1, before2 = _tokens_before(text1, lo1, start1), _tokens_before(text2, lo2, start2)
        matched = 0
        for m1, m2 in zip(reversed(before1), reversed(before2)):
            if normalize_token(m1.group()) != normalize_token(m2.group()):
                return start1, end1, start2, end2
            start1, start2 = m1.start(), m2.start()
            matched += 1
        # Every pair agreed: a side ran out of tokens.  Unless it was at the start
        # of its text, its window was too short: widen it and go on.
        if (matched == len(before1) and lo1 > 0) or (matched == len(before2) and lo2 > 0):
            window *= 2
            continue
        break
    return start1, end1, start2, end2


def _tokens_before(text: str, lo: int, hi: int) -> List["re.Match[str]"]:
    """The word matches of ``text[lo:hi]`` (with offsets in ``text``), without the
    first one when it starts at ``lo > 0``: the edge may have cut it."""
    matches = list(WORD.finditer(text, lo, hi))
    if lo > 0 and matches and matches[0].start() == lo:
        del matches[0]
    return matches
