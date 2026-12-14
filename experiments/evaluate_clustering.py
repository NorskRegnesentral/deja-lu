"""Evaluation of the detection of text reuse on the test documents of ``testdocs.py``.

Setting: a compact index (``min_df >= 2``) built over a corpus *and* a file of test
documents (``test_documents.jsonl``, placed with the corpus files before indexing).
Every test document derives from a ``source_doc_id`` of the corpus: a *positive*
holds a lightly edited passage of its source, padded with out-of-corpus text; a
*negative* is a thorough paraphrase of its source, which shares no passage with it.
The expected outcome is thus known for every ``(test document, source)`` pair, and so
is the span of the shared passage in a positive (its ``passage_span`` field, recorded
by the generator; a file without it is refused, see :func:`passage_span`).

Two levels are evaluated, with the parameters of a clustering run
(:class:`deja_lu.clustering.ClusteringParams`):

1. **Pairs** (:func:`evaluate_pairs`): the chain comparator alone.  Each test
   document is compared with its source; the score is that of their heaviest
   chain (0 without any) and the pair is *detected* when the score reaches the
   threshold of the run (``min_fragment_length``, ``min_probability``, ``edit_rate``).
   Metrics: recall on the positives, false-positive rate on the negatives, the AUC
   of the score, the recall at zero false positives (positives scoring above every
   negative), score quantiles per class, and for the detected positives the
   localisation of the heaviest chain against the true span: start error and end
   undershoot of the recorded span (first to last matched k-gram), start and end
   errors of the exact span settled against the texts (``utils.exact_bounds``;
   skipped when the index did not record the document locations), and the
   intersection over union of both spans with the truth.
2. **Clustering** (:func:`evaluate_clustering`): the whole edge extraction
   (:func:`deja_lu.clustering.cluster_docs`) on the test documents and their
   sources, then on the corpus documents their edges reach, for a few rounds
   (``EXPANSION_ROUNDS``), so that the clusters (connected components of the edges)
   joining them are known.  A pair is clustered when the test document lands in
   the cluster of its source: directly (*linked*: an edge joins them) or through
   other documents (*clustered*: e.g. through a copy of the source elsewhere in
   the corpus, the hub of the passage).  An edge touching a positive counts only
   if it overlaps the true passage: the rest of a positive is out-of-corpus
   padding.  Recall is the rate of positives clustered with their source, the
   false-positive rate that of negatives.  Candidate generation is measured apart
   (:func:`deja_lu.clustering.candidate_votes`): whether the source of each
   positive qualified as a candidate at all, which tells a miss of the voting from
   a chain rejected by the comparator.

Usage::

    python -m experiments.evaluate_clustering INDEX_DIR test_documents.jsonl [--out_dir DIR] [key=value ...]

where the ``key=value`` words override :class:`ClusteringParams` fields.  The summary
is printed and, with ``--out_dir``, written to ``summary.json`` next to one record
per test document in ``results.jsonl``.  :func:`evaluate` does the same from Python
and returns the summary; ``experiments/tune_clustering.py`` runs it over parameter
grids and several indexes.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import orjson
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deja_lu import utils  # noqa: E402
from deja_lu.clustering import EDGE_FIELDS, ClusteringParams, candidate_votes, cluster_docs  # noqa: E402
from deja_lu.comparators import FingerprintChainComparator  # noqa: E402
from deja_lu.indexes import ForwardIndex  # noqa: E402

POSITIVE, NEGATIVE = "positive", "negative"  # the ``type`` of a test document (testdocs.POSITIVE / NEGATIVE)
QUANTILES = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)
# Rounds of clustering of the corpus documents reached by the edges of the test
# documents and their sources (see _expanded_edges).
EXPANSION_ROUNDS = 3


# ---------------------------------------------------------------------------
# Test documents
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class TestDoc:
    """A test document resolved against the index."""

    name: str
    label: str  # POSITIVE or NEGATIVE
    source_name: str
    doc_id: int
    source_id: int
    span: Optional[Tuple[int, int]] = None  # the shared passage in the test document (positives)
    oracle_score: Optional[float] = None
    nb_edits: Optional[int] = None


def passage_span(doc: dict) -> Tuple[int, int]:
    """The character span ``[start, end)`` of the edited passage inside the text of a
    positive test document: its ``passage_span`` field, or, for files generated
    before that field existed, the span computed from the padding passages
    (``before`` / ``after``, joined to the passage with single spaces; see
    ``testdocs.PositiveGenerator.pad``).  Raises ``ValueError`` when neither is
    there: without the span the whole text would pass for the passage, and the
    localisation and the edges counted as hits would be meaningless."""
    if doc.get("passage_span") is not None:
        start, end = doc["passage_span"]
        return int(start), int(end)
    if doc.get("before") is not None and doc.get("after") is not None:
        start = sum(len(p["added"]) + 1 for p in doc["before"])
        end = len(doc["text"]) - sum(len(p["added"]) + 1 for p in doc["after"])
        return start, end
    raise ValueError(
        f"positive test document {doc.get('id')!r} has no 'passage_span' (nor 'before'/'after' padding): "
        "regenerate the test documents with experiments/testdocs.py, which records the span of the passage"
    )


def load_test_docs(path: str, index: ForwardIndex) -> Tuple[List[TestDoc], Dict[str, int]]:
    """The test documents of a JSONL file (see ``testdocs.py``) that are in the index
    together with their source, and counts of those skipped (``not_indexed``: the
    document or its source is missing from the index, typically filtered out by a
    length bound; ``unknown_type``)."""
    docs: List[TestDoc] = []
    skipped = {"not_indexed": 0, "unknown_type": 0}
    for line in utils.stream_lines(path):
        doc = orjson.loads(line)
        label = doc.get("type")
        if label not in (POSITIVE, NEGATIVE):
            skipped["unknown_type"] += 1
            continue
        name, source = str(doc["id"]), str(doc["source_doc_id"])
        try:
            doc_id, source_id = index.doc_id(name), index.doc_id(source)
        except KeyError:
            skipped["not_indexed"] += 1
            continue
        docs.append(
            TestDoc(
                name, label, source, doc_id, source_id,
                span=passage_span(doc) if label == POSITIVE else None,
                oracle_score=doc.get("oracle_score"), nb_edits=doc.get("nb_edits"),
            )
        )
    return docs, skipped


# ---------------------------------------------------------------------------
# Level 1: pairs
# ---------------------------------------------------------------------------


class PreparedCache:
    """Prepared forward entries of documents, read from the index once (they do not
    depend on the comparator's parameters, so parameter sweeps share them)."""

    def __init__(self, index: ForwardIndex):
        self.index = index
        self._prepared: Dict[int, Any] = {}

    def __call__(self, doc_id: int):
        if doc_id not in self._prepared:
            self._prepared[doc_id] = FingerprintChainComparator.prepare(self.index.forward(doc_id))
        return self._prepared[doc_id]

    def load(self, doc_ids: Iterable[int]) -> None:
        missing = sorted({int(d) for d in doc_ids} - set(self._prepared))
        for d, entries in zip(missing, self.index.forward_batch(missing)):
            self._prepared[d] = FingerprintChainComparator.prepare(entries)


def evaluate_pairs(
    index: ForwardIndex,
    docs: Sequence[TestDoc],
    params: ClusteringParams,
    prepared: Optional[PreparedCache] = None,
    comparator: Optional[FingerprintChainComparator] = None,
) -> Tuple[Dict[str, Any], List[dict]]:
    """Level 1 (see the module docstring): ``(summary, records)`` with one record per
    test document (its score, probability, detection and the heaviest chain's spans)."""
    comparator = comparator or params.comparator(index)
    prepared = prepared or PreparedCache(index)
    prepared.load([d.doc_id for d in docs] + [d.source_id for d in docs])
    texts = _texts_of(index, [d.doc_id for d in docs] + [d.source_id for d in docs])
    threshold = comparator.min_score(params.min_fragment_length, params.min_probability)
    records = []
    for doc in docs:
        chains = comparator.chains_of_prepared(prepared(doc.doc_id), prepared(doc.source_id), 0.0)
        record = {
            "id": doc.name, "type": doc.label, "source_doc_id": doc.source_name,
            "oracle_score": doc.oracle_score, "nb_edits": doc.nb_edits, "true_span": doc.span,
            "n_chains": int(len(chains)), "score": 0.0, "chain": None,
        }
        if len(chains):
            best = chains[np.argmax(chains["score"])]
            record["score"] = float(best["score"])
            chain = {
                "n_fingerprints": int(best["n_fingerprints"]),
                "start": int(best["start1"]), "end": int(best["end1"]),
                "source_start": int(best["start2"]), "source_end": int(best["end2"]),
            }
            if texts is not None:
                exact = utils.exact_bounds(
                    texts[doc.doc_id], texts[doc.source_id],
                    chain["start"], chain["end"], chain["source_start"], chain["source_end"],
                )
                chain.update(zip(("exact_start", "exact_end", "source_exact_start", "source_exact_end"), exact))
            record["chain"] = chain
            if doc.span is not None:
                record["localisation"] = localisation(chain, doc.span)
        record["probability"] = float(comparator._to_probability(record["score"], params.min_fragment_length))
        record["detected"] = bool(record["score"] >= threshold)
        records.append(record)
    return summarise_pairs(records, threshold), records


def _texts_of(index: ForwardIndex, doc_ids: Iterable[int]) -> Optional[Dict[int, str]]:
    """The texts of documents by id, read back from the corpus, or None when the
    index did not record their locations."""
    ids = sorted({int(d) for d in doc_ids})
    try:
        return {d: doc["text"] for d, doc in zip(ids, index.retrieve_docs_by_id(ids))}
    except ValueError:
        return None


def localisation(chain: dict, span: Tuple[int, int]) -> Dict[str, float]:
    """How a chain's spans in the test document sit against the true passage span
    ``[start, end)``: ``start_error`` (recorded start minus true start: positive
    when the chain starts late, as it should), ``end_undershoot`` (true end minus
    recorded end: positive when the recorded end stops short, as it should), the
    intersection over union ``iou`` of the recorded span with the truth, and, when
    the chain carries exact bounds, ``exact_start_error``, ``exact_end_error``
    (exact bound minus true bound, zero when settled exactly) and ``exact_iou``."""
    start, end = span
    loc = {
        "start_error": chain["start"] - start,
        "end_undershoot": end - chain["end"],
        "iou": _iou((chain["start"], chain["end"]), span),
    }
    if "exact_start" in chain:
        loc.update(
            exact_start_error=chain["exact_start"] - start,
            exact_end_error=chain["exact_end"] - end,
            exact_iou=_iou((chain["exact_start"], chain["exact_end"]), span),
        )
    return loc


def _iou(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def summarise_pairs(records: Sequence[dict], threshold: float) -> Dict[str, Any]:
    pos = [r for r in records if r["type"] == POSITIVE]
    neg = [r for r in records if r["type"] == NEGATIVE]
    pos_scores = np.array([r["score"] for r in pos], dtype=np.float64)
    neg_scores = np.array([r["score"] for r in neg], dtype=np.float64)
    summary: Dict[str, Any] = {
        "n_positives": len(pos),
        "n_negatives": len(neg),
        "threshold": float(threshold),
        "recall": _rate(sum(r["detected"] for r in pos), len(pos)),
        "false_positive_rate": _rate(sum(r["detected"] for r in neg), len(neg)),
        "auc": auc(pos_scores, neg_scores),
        "recall_at_zero_fp": _rate(int(np.sum(pos_scores > neg_scores.max())), len(pos)) if len(pos) and len(neg) else None,
        "positive_scores": quantiles(pos_scores),
        "negative_scores": quantiles(neg_scores),
        "positives_without_chain": _rate(sum(r["n_chains"] == 0 for r in pos), len(pos)),
        "negatives_with_chain": _rate(sum(r["n_chains"] > 0 for r in neg), len(neg)),
    }
    located = [r["localisation"] for r in pos if r["detected"] and "localisation" in r]
    summary["localisation"] = _localisation_stats(located)
    if located:
        summary["localisation"]["span_inside_truth"] = _rate(
            sum(loc["start_error"] >= 0 and loc["end_undershoot"] >= 0 for loc in located), len(located)
        )
        if all("exact_iou" in loc for loc in located):
            summary["localisation"]["exact_span_inside_truth"] = _rate(
                sum(loc["exact_start_error"] >= 0 and loc["exact_end_error"] <= 0 for loc in located), len(located)
            )
            summary["localisation"]["exact_span_equals_truth"] = _rate(
                sum(loc["exact_start_error"] == 0 and loc["exact_end_error"] == 0 for loc in located), len(located)
            )
    return summary


LOCALISATION_KEYS = ("start_error", "end_undershoot", "iou", "exact_start_error", "exact_end_error", "exact_iou")


def _localisation_stats(located: Sequence[dict]) -> Optional[Dict[str, Any]]:
    """Median, mean and 5/95 % quantiles of each :func:`localisation` measure (the
    exact ones when every record has them)."""
    if not located:
        return None
    stats: Dict[str, Any] = {"n": len(located)}
    for key in LOCALISATION_KEYS:
        if not all(key in loc for loc in located):
            continue
        values = np.array([loc[key] for loc in located], dtype=np.float64)
        stats[key] = {
            "median": float(np.median(values)), "mean": float(np.mean(values)),
            "q05": float(np.quantile(values, 0.05)), "q95": float(np.quantile(values, 0.95)),
        }
    return stats


def auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> Optional[float]:
    """Area under the ROC curve of a score (Mann-Whitney statistic; ties count half)."""
    if not len(pos_scores) or not len(neg_scores):
        return None
    ranks = rankdata(np.concatenate([pos_scores, neg_scores]))
    u = ranks[: len(pos_scores)].sum() - len(pos_scores) * (len(pos_scores) + 1) / 2
    return float(u / (len(pos_scores) * len(neg_scores)))


def quantiles(values: np.ndarray) -> Optional[Dict[str, float]]:
    if not len(values):
        return None
    return {f"q{int(round(q * 100)):02d}": float(v) for q, v in zip(QUANTILES, np.quantile(values, QUANTILES))}


def _rate(count: int, total: int) -> Optional[float]:
    return count / total if total else None


# ---------------------------------------------------------------------------
# Level 2: clustering
# ---------------------------------------------------------------------------


def evaluate_clustering(
    index: ForwardIndex,
    docs: Sequence[TestDoc],
    params: ClusteringParams,
    comparator: Optional[FingerprintChainComparator] = None,
    expansion_rounds: int = EXPANSION_ROUNDS,
) -> Tuple[Dict[str, Any], List[dict]]:
    """Level 2 (see the module docstring): ``(summary, records)`` with one record per
    test document (its outcome and its edges)."""
    comparator = comparator or params.comparator(index)
    doc_ids = np.unique(np.array([d.doc_id for d in docs] + [d.source_id for d in docs], dtype=np.int64))
    edges, n_expanded, complete = _expanded_edges(
        index, comparator, params, cluster_docs(index, comparator, doc_ids, params), doc_ids, expansion_rounds
    )
    find = _cluster_finder(edges, {d.doc_id: d for d in docs})
    votes = candidate_votes(index, doc_ids, params)
    texts = _texts_of(index, doc_ids)
    vote_of_pair = {(int(v["doc"]), int(v["candidate"])): float(v["votes"]) for v in votes}
    by_doc: Dict[int, list] = {}
    for e in edges:
        by_doc.setdefault(int(e["doc1"]), []).append(e)
        by_doc.setdefault(int(e["doc2"]), []).append(e)

    records = []
    for doc in docs:
        later, earlier = max(doc.doc_id, doc.source_id), min(doc.doc_id, doc.source_id)
        own = by_doc.get(doc.doc_id, [])
        to_source = [e for e in own if {int(e["doc1"]), int(e["doc2"])} == {doc.doc_id, doc.source_id}]
        if doc.span is not None:  # a positive: the edge must cover the passage
            to_source = [e for e in to_source if _overlaps(_span_in(e, doc.doc_id), doc.span)]
        others = [e for e in own if doc.source_id not in (int(e["doc1"]), int(e["doc2"]))]
        if doc.span is not None:
            others = [e for e in others if _overlaps(_span_in(e, doc.doc_id), doc.span)]
        if to_source:
            outcome = "linked"
        elif find(doc.doc_id) == find(doc.source_id):
            outcome = "clustered"
        else:
            outcome = "missed" if doc.label == POSITIVE else "clean"
        record = {
            "id": doc.name, "type": doc.label, "source_doc_id": doc.source_name,
            "outcome": outcome,
            "same_cluster": outcome in ("linked", "clustered"),
            "source_votes": vote_of_pair.get((later, earlier), 0.0),
            "n_edges": len(own),
            "n_edges_to_others": len(others),
            "edges": [_edge_record(index, e) for e in own],
        }
        if to_source:
            best = max(to_source, key=lambda e: float(e["score"]))
            record["score"] = float(best["score"])
            if doc.span is not None:
                chain = dict(zip(("start", "end"), _span_in(best, doc.doc_id)))
                if texts is not None:
                    exact = utils.exact_bounds(
                        texts[int(best["doc1"])], texts[int(best["doc2"])],
                        *(int(best[f]) for f in ("doc1_start", "doc1_end", "doc2_start", "doc2_end")),
                    )
                    side = 0 if int(best["doc1"]) == doc.doc_id else 2
                    chain["exact_start"], chain["exact_end"] = exact[side], exact[side + 1]
                record["localisation"] = localisation(chain, doc.span)
        records.append(record)
    summary = summarise_clustering(records, params)
    summary.update({"expanded_docs": n_expanded, "expansion_complete": complete})
    return summary, records


def _expanded_edges(
    index: ForwardIndex,
    comparator: FingerprintChainComparator,
    params: ClusteringParams,
    edges: np.ndarray,
    done_ids: np.ndarray,
    rounds: int,
) -> Tuple[np.ndarray, int, bool]:
    """``edges`` (those of ``done_ids``) plus the edges of the documents they reach,
    then of the documents those reach, and so on for up to ``rounds`` rounds: the
    part of the corpus clustering that connects the test documents to their
    sources.  Returns the edges, the number of documents added and whether the
    expansion reached every document (otherwise the clusters may be incomplete)."""
    done = set(done_ids.tolist())
    batches = [edges]
    for _ in range(rounds + 1):
        last = batches[-1]
        new = np.array(sorted(set(np.concatenate([last["doc1"], last["doc2"]]).tolist()) - done), dtype=np.int64)
        if not len(new) or len(batches) > rounds:
            break
        batches.append(cluster_docs(index, comparator, new, params))
        done.update(new.tolist())
    return np.concatenate(batches), len(done) - len(done_ids), not len(new)


def _cluster_finder(edges: np.ndarray, tests: Dict[int, TestDoc]):
    """The cluster representative of a document (a function) under the connected
    components of ``edges``.  An edge touching a positive test document counts only
    if it overlaps its passage: the rest of the document is padding, shared by
    several positives when the out-of-corpus sample is reused, and not reuse."""
    parent: Dict[int, int] = {}

    def find(x: int) -> int:
        root = x
        while parent.get(root, root) != root:
            root = parent[root]
        while x != root:
            parent[x], x = root, parent[x]
        return root

    for e in edges:
        a, b = int(e["doc1"]), int(e["doc2"])
        if all(_on_passage(e, tests.get(d)) for d in (a, b)):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    return find


def _on_passage(edge, doc: Optional[TestDoc]) -> bool:
    return doc is None or doc.span is None or _overlaps(_span_in(edge, doc.doc_id), doc.span)


def _span_in(edge, doc_id: int) -> Tuple[int, int]:
    """``(start, end)`` of an edge on the side of ``doc_id``."""
    side = "doc1" if int(edge["doc1"]) == doc_id else "doc2"
    return int(edge[f"{side}_start"]), int(edge[f"{side}_end"])


def _overlaps(span: Tuple[int, int], truth: Tuple[int, int]) -> bool:
    return span[0] < truth[1] and truth[0] < span[1]


def _edge_record(index: ForwardIndex, e) -> dict:
    record = {"doc1": index.doc_name(int(e["doc1"])), "doc2": index.doc_name(int(e["doc2"]))}
    record.update({f: int(e[f]) for f in EDGE_FIELDS[2:-1]})
    record["score"] = float(e["score"])
    return record


def summarise_clustering(records: Sequence[dict], params: ClusteringParams) -> Dict[str, Any]:
    pos = [r for r in records if r["type"] == POSITIVE]
    neg = [r for r in records if r["type"] == NEGATIVE]
    candidates = [r for r in pos if r["source_votes"] >= params.min_votes]
    summary: Dict[str, Any] = {
        "n_positives": len(pos),
        "n_negatives": len(neg),
        "recall": _rate(sum(r["same_cluster"] for r in pos), len(pos)),
        "linked": _rate(sum(r["outcome"] == "linked" for r in pos), len(pos)),
        "clustered": _rate(sum(r["outcome"] == "clustered" for r in pos), len(pos)),
        "missed": _rate(sum(r["outcome"] == "missed" for r in pos), len(pos)),
        "false_positive_rate": _rate(sum(r["same_cluster"] for r in neg), len(neg)),
        "source_was_candidate": _rate(len(candidates), len(pos)),
        "recall_given_candidate": _rate(sum(r["same_cluster"] for r in candidates), len(candidates)),
        "negatives_source_was_candidate": _rate(sum(r["source_votes"] >= params.min_votes for r in neg), len(neg)),
        "edges_to_others_per_doc": float(np.mean([r["n_edges_to_others"] for r in records])) if records else None,
    }
    located = [r["localisation"] for r in pos if "localisation" in r]
    summary["localisation"] = _localisation_stats(located)
    return summary


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def evaluate(
    index: Union[str, ForwardIndex],
    test_documents: Union[str, Sequence[TestDoc]],
    params: Optional[ClusteringParams] = None,
    out_dir: Optional[str] = None,
    levels: Sequence[str] = ("pairs", "clustering"),
    prepared: Optional[PreparedCache] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Run the evaluation ``levels`` on an index and return the summary (a JSON-able
    dictionary with the parameters, the index metadata and one entry per level).
    With ``out_dir``, write ``summary.json`` and ``results.jsonl`` (one record per
    test document and level) there."""
    params = params or ClusteringParams()
    owns = isinstance(index, str)
    index = ForwardIndex(index) if owns else index
    try:
        if isinstance(test_documents, str):
            docs, skipped = load_test_docs(test_documents, index)
        else:
            docs, skipped = list(test_documents), {}
        summary: Dict[str, Any] = {
            "index": index.index_dir,
            "index_metadata": index.get_metadata(),
            "params": params.to_dict(),
            "n_test_docs": len(docs),
            "skipped": skipped,
        }
        records: Dict[str, List[dict]] = {}
        comparator = params.comparator(index)
        summary["avg_chars_per_word"] = comparator.avg_chars_per_word
        if "pairs" in levels:
            summary["pairs"], records["pairs"] = evaluate_pairs(index, docs, params, prepared, comparator)
        if "clustering" in levels:
            summary["clustering"], records["clustering"] = evaluate_clustering(index, docs, params, comparator)
    finally:
        if owns:
            index.close()
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        with open(os.path.join(out_dir, "results.jsonl"), "wb") as f:
            for level, recs in records.items():
                for r in recs:
                    f.write(orjson.dumps({"level": level, **r}, option=orjson.OPT_SERIALIZE_NUMPY) + b"\n")
    if not quiet:
        print(format_summary(summary))
    return summary


def format_summary(summary: Dict[str, Any]) -> str:
    """A readable account of a summary."""
    meta = summary["index_metadata"]
    lines = [
        f"Index: {summary.get('index')} (k = {meta['length']}, w = {meta['window_size']}); "
        f"{summary['n_test_docs']} test documents, skipped: {summary['skipped']}",
    ]
    pairs = summary.get("pairs")
    if pairs:
        lines.append(
            f"Pairs: threshold {pairs['threshold']:.1f}; recall {_pct(pairs['recall'])}, "
            f"FPR {_pct(pairs['false_positive_rate'])}, AUC {_fmt(pairs['auc'])}, "
            f"recall at zero FP {_pct(pairs['recall_at_zero_fp'])}"
        )
        for label in ("positive", "negative"):
            q = pairs[f"{label}_scores"]
            if q:
                lines.append(f"  {label} scores: " + ", ".join(f"{k} {v:.1f}" for k, v in q.items()))
        loc = pairs.get("localisation")
        if loc:
            lines.append(
                f"  localisation ({loc['n']} detected positives): start error {loc['start_error']['median']:+.0f}, "
                f"end undershoot {loc['end_undershoot']['median']:+.0f} (medians, chars); IoU {loc['iou']['median']:.2f}; "
                f"span inside truth {_pct(loc['span_inside_truth'])}"
            )
            if "exact_iou" in loc:
                lines.append(
                    f"  exact bounds: start error {loc['exact_start_error']['median']:+.0f}, "
                    f"end error {loc['exact_end_error']['median']:+.0f} (medians, chars); IoU {loc['exact_iou']['median']:.2f}; "
                    f"inside truth {_pct(loc['exact_span_inside_truth'])}, equal to truth {_pct(loc['exact_span_equals_truth'])}"
                )
    clus = summary.get("clustering")
    if clus:
        lines.append(
            f"Clustering: recall {_pct(clus['recall'])} (in the cluster of their source: linked directly "
            f"{_pct(clus['linked'])}, through other documents {_pct(clus['clustered'])}), missed {_pct(clus['missed'])}; "
            f"FPR {_pct(clus['false_positive_rate'])}; "
            f"source was a candidate {_pct(clus['source_was_candidate'])} (recall given candidate {_pct(clus['recall_given_candidate'])}); "
            f"edges to other documents per document {_fmt(clus['edges_to_others_per_doc'])}"
        )
        if not clus.get("expansion_complete", True):
            lines.append(
                f"  clusters cut after {EXPANSION_ROUNDS} rounds of expansion ({clus['expanded_docs']} corpus documents): "
                "recall and FPR are lower bounds"
            )
    return "\n".join(lines)


def _pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("index_dir", help="Compact index holding the corpus and the test documents")
    parser.add_argument("test_documents", help="JSONL file of test documents (testdocs.py)")
    parser.add_argument("--out_dir", default=None, help="Write summary.json and results.jsonl there")
    parser.add_argument("--levels", default="pairs,clustering", help="Comma-separated levels to run (default: both)")
    parser.add_argument("overrides", nargs="*", help="ClusteringParams overrides, key=value")
    args = parser.parse_intermixed_args(argv)  # key=value words may follow the options
    params = ClusteringParams(**utils.parse_overrides(args.overrides))
    evaluate(args.index_dir, args.test_documents, params, args.out_dir, levels=args.levels.split(","))


if __name__ == "__main__":
    main()
