"""Evaluation of the detection of text reuse on the test documents of ``testdocs.py``.

Setting: a compact index (``min_df >= 2``) built over a corpus *and* a file of test
documents (``test_documents.jsonl``, placed with the corpus files before indexing).
Every test document derives from a ``source_doc_id`` of the corpus: a *positive*
holds a lightly edited passage of its source, padded with out-of-corpus text; a
*negative* is a thorough paraphrase of its source, which shares no passage with it.
The expected outcome is thus known for every ``(test document, source)`` pair, and so
is the span of the shared passage in a positive (from the lengths of its padding).

Two levels are evaluated, with the parameters of a clustering run
(:class:`deja_lu.clustering.ClusteringParams`):

1. **Pairs** (:func:`evaluate_pairs`): the chain comparator alone.  Each test
   document is compared with its source; the score is the weight of their heaviest
   chain (0 without any) and the pair is *detected* when the score reaches the
   threshold of the run (``min_fragment_length``, ``min_probability``, ``edit_rate``).
   Metrics: recall on the positives, false-positive rate on the negatives, the AUC
   of the score, the recall at zero false positives (positives scoring above every
   negative), score quantiles per class, and for the detected positives the
   localisation of the heaviest chain against the true span: start error, strict-end
   undershoot, loose-end overshoot and the intersection over union of the
   ``[start, strict_end)`` and ``[start, loose_end)`` spans.
2. **Clustering** (:func:`evaluate_clustering`): the whole edge extraction
   (:func:`deja_lu.clustering.cluster_docs`) on the test documents and their
   sources (a test document links to its source whichever of the two has the
   smaller id).  A positive is *linked* when an edge joins it to its source with a
   span overlapping the true passage; linked to *another* document otherwise (its
   source may have copies in the corpus, whose hub takes the edge: neither a hit nor
   a miss), or *missed*.  A negative with an edge to its source is a false positive.
   Candidate generation is measured apart (:func:`deja_lu.clustering.candidate_votes`):
   whether the source of each positive qualified as a candidate at all, which tells a
   miss of the voting from a chain rejected by the comparator.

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
from deja_lu.clustering import ClusteringParams, candidate_votes, cluster_docs  # noqa: E402
from deja_lu.comparators import FingerprintChainComparator  # noqa: E402
from deja_lu.indexes import ForwardIndex  # noqa: E402

POSITIVE, NEGATIVE = "positive", "negative"  # the ``type`` of a test document (testdocs.POSITIVE / NEGATIVE)
QUANTILES = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)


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
    positive test document, from its padding (``before`` / ``after`` passages, joined
    to the passage with single spaces; see ``testdocs.PositiveGenerator.pad``)."""
    start = sum(len(p["added"]) + 1 for p in doc.get("before", []))
    end = len(doc["text"]) - sum(len(p["added"]) + 1 for p in doc.get("after", []))
    return start, end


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
            best = chains[np.argmax(chains["weight"])]
            record["score"] = float(best["weight"])
            record["chain"] = {
                "n_fingerprints": int(best["n_fingerprints"]),
                "start": int(best["start1"]), "strict_end": int(best["strict_end1"]), "loose_end": int(best["loose_end1"]),
                "source_start": int(best["start2"]), "source_strict_end": int(best["strict_end2"]),
                "source_loose_end": int(best["loose_end2"]),
            }
            if doc.span is not None:
                record["localisation"] = localisation(record["chain"], doc.span)
        record["probability"] = float(comparator._to_probability(record["score"], params.min_fragment_length))
        record["detected"] = bool(record["score"] >= threshold)
        records.append(record)
    return summarise_pairs(records, threshold), records


def localisation(chain: dict, span: Tuple[int, int]) -> Dict[str, float]:
    """How a chain's spans in the test document sit against the true passage span
    ``[start, end)``: ``start_error`` (chain start minus true start: positive when
    the chain starts late), ``strict_undershoot`` (true end minus strict end:
    positive when the strict end stops short, as it should), ``loose_overshoot``
    (loose end minus true end: positive when the loose end runs past, as it should)
    and the intersection over union of the strict and loose spans with the truth."""
    start, end = span
    return {
        "start_error": chain["start"] - start,
        "strict_undershoot": end - chain["strict_end"],
        "loose_overshoot": chain["loose_end"] - end,
        "strict_iou": _iou((chain["start"], chain["strict_end"]), span),
        "loose_iou": _iou((chain["start"], chain["loose_end"]), span),
    }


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
        summary["localisation"]["strict_span_inside_truth"] = _rate(
            sum(loc["start_error"] >= 0 and loc["strict_undershoot"] >= 0 for loc in located), len(located)
        )
        summary["localisation"]["loose_end_past_truth"] = _rate(sum(loc["loose_overshoot"] >= 0 for loc in located), len(located))
    return summary


LOCALISATION_KEYS = ("start_error", "strict_undershoot", "loose_overshoot", "strict_iou", "loose_iou")


def _localisation_stats(located: Sequence[dict]) -> Optional[Dict[str, Any]]:
    """Median, mean and 5/95 % quantiles of each :func:`localisation` measure."""
    if not located:
        return None
    stats: Dict[str, Any] = {"n": len(located)}
    for key in LOCALISATION_KEYS:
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
) -> Tuple[Dict[str, Any], List[dict]]:
    """Level 2 (see the module docstring): ``(summary, records)`` with one record per
    test document (its outcome and its edges)."""
    comparator = comparator or params.comparator(index)
    doc_ids = np.unique(np.array([d.doc_id for d in docs] + [d.source_id for d in docs], dtype=np.int64))
    edges = cluster_docs(index, comparator, doc_ids, params)
    votes = candidate_votes(index, doc_ids, params)
    vote_of_pair = {(int(v["doc"]), int(v["candidate"])): float(v["votes"]) for v in votes}
    by_doc: Dict[int, list] = {}
    for e in edges:
        by_doc.setdefault(int(e["doc"]), []).append(e)
        by_doc.setdefault(int(e["other"]), []).append(e)

    records = []
    for doc in docs:
        later, earlier = max(doc.doc_id, doc.source_id), min(doc.doc_id, doc.source_id)
        own = by_doc.get(doc.doc_id, [])
        to_source = [e for e in own if {int(e["doc"]), int(e["other"])} == {doc.doc_id, doc.source_id}]
        if doc.span is not None:  # a positive: the edge must cover the passage
            to_source = [e for e in to_source if _overlaps(_span_in(e, doc.doc_id), doc.span)]
        others = [e for e in own if doc.source_id not in (int(e["doc"]), int(e["other"]))]
        if doc.span is not None:
            others = [e for e in others if _overlaps(_span_in(e, doc.doc_id), doc.span)]
        if to_source:
            outcome = "linked"
        elif others and doc.label == POSITIVE:
            outcome = "linked_other"
        else:
            outcome = "missed" if doc.label == POSITIVE else "clean"
        record = {
            "id": doc.name, "type": doc.label, "source_doc_id": doc.source_name,
            "outcome": outcome,
            "source_votes": vote_of_pair.get((later, earlier), 0.0),
            "n_edges": len(own),
            "n_edges_to_others": len(others),
            "edges": [_edge_record(index, e) for e in own],
        }
        if to_source:
            best = max(to_source, key=lambda e: float(e["weight"]))
            record["weight"] = float(best["weight"])
            if doc.span is not None:
                span = _span_in(best, doc.doc_id)
                record["localisation"] = localisation({"start": span[0], "strict_end": span[1], "loose_end": span[2]}, doc.span)
        records.append(record)
    return summarise_clustering(records, params), records


def _span_in(edge, doc_id: int) -> Tuple[int, int, int]:
    """``(start, strict_end, loose_end)`` of an edge on the side of ``doc_id``."""
    side = "doc" if int(edge["doc"]) == doc_id else "other"
    return int(edge[f"{side}_start"]), int(edge[f"{side}_strict_end"]), int(edge[f"{side}_loose_end"])


def _overlaps(span: Tuple[int, int, int], truth: Tuple[int, int]) -> bool:
    return span[0] < truth[1] and truth[0] < span[1]


def _edge_record(index: ForwardIndex, e) -> dict:
    return {
        "doc": index.doc_name(int(e["doc"])), "other": index.doc_name(int(e["other"])),
        "doc_span": [int(e["doc_start"]), int(e["doc_strict_end"]), int(e["doc_loose_end"])],
        "other_span": [int(e["other_start"]), int(e["other_strict_end"]), int(e["other_loose_end"])],
        "weight": float(e["weight"]),
    }


def summarise_clustering(records: Sequence[dict], params: ClusteringParams) -> Dict[str, Any]:
    pos = [r for r in records if r["type"] == POSITIVE]
    neg = [r for r in records if r["type"] == NEGATIVE]
    candidates = [r for r in pos if r["source_votes"] >= params.min_votes]
    summary: Dict[str, Any] = {
        "n_positives": len(pos),
        "n_negatives": len(neg),
        "linked": _rate(sum(r["outcome"] == "linked" for r in pos), len(pos)),
        "linked_other": _rate(sum(r["outcome"] == "linked_other" for r in pos), len(pos)),
        "missed": _rate(sum(r["outcome"] == "missed" for r in pos), len(pos)),
        "false_positive_rate": _rate(sum(r["outcome"] == "linked" for r in neg), len(neg)),
        "source_was_candidate": _rate(len(candidates), len(pos)),
        "linked_given_candidate": _rate(sum(r["outcome"] == "linked" for r in candidates), len(candidates)),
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
                f"strict undershoot {loc['strict_undershoot']['median']:+.0f}, loose overshoot {loc['loose_overshoot']['median']:+.0f} "
                f"(medians, chars); IoU strict {loc['strict_iou']['median']:.2f}, loose {loc['loose_iou']['median']:.2f}; "
                f"strict span inside truth {_pct(loc['strict_span_inside_truth'])}, loose end past truth {_pct(loc['loose_end_past_truth'])}"
            )
    clus = summary.get("clustering")
    if clus:
        lines.append(
            f"Clustering: linked {_pct(clus['linked'])}, linked to another document {_pct(clus['linked_other'])}, "
            f"missed {_pct(clus['missed'])}; FPR {_pct(clus['false_positive_rate'])}; "
            f"source was a candidate {_pct(clus['source_was_candidate'])} (linked given candidate {_pct(clus['linked_given_candidate'])}); "
            f"edges to other documents per document {_fmt(clus['edges_to_others_per_doc'])}"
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
