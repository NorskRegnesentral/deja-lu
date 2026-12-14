"""Sweeps of the post-hoc parameters of the clustering over existing indexes.

The parameters that can be explored without rebuilding an index are those of
:class:`deja_lu.clustering.ClusteringParams`: the chain threshold (``edit_rate``,
``min_fragment_length``, ``min_probability``), the chain geometry
(``position_threshold``, ``offset_threshold``, ``min_cluster_size``), the candidate
generation (``seeds``, ``omega``, ``votes``, ``min_votes``, ``head_length``,
``max_df``, ``max_targets``) and ``rarity_weighted``.  The winnowing parameters
``k`` (``length``) and ``w`` (``window_size``) are baked into an index: this script
never builds one, but evaluates every index it is given -- or finds -- so that
indexes built with several ``(k, w)`` can be compared on the same test documents.

Every index must hold the test documents (see ``evaluate_clustering.py``).  For each
index and each point of the parameter grid, :func:`evaluate_clustering.evaluate` is
run and one row is appended to a CSV file (the pairs level reuses the prepared
documents across the grid; an interrupted sweep keeps the rows written so far).  The
best configurations are printed at the end.

Usage::

    python -m experiments.tune_clustering test_documents.jsonl results.csv \\
        --corpus_dir /cluster/work/projects/nn9850k/hplt \\
        --grid edit_rate=0.1,0.2,0.3 min_probability=0.5,0.9 offset_threshold=65,150 \\
        --base omega=10 --levels pairs,clustering --rank_by recall_at_zero_fp

``--corpus_dir`` looks for the compact indexes ``finalindex(k,w,K)`` (or a single
complete ``partialindex(k,w,K)_<file>``) of a corpus directory, for any ``k``, ``w``
and ``K``; ``--indexes`` names index directories directly.  ``--grid`` words are
``param=v1,v2,...`` (Python literals), ``--base`` words set the other parameters.
"""

from __future__ import annotations

import argparse
import ast
import csv
import dataclasses
import itertools
import os
import re
import sys
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deja_lu import indexes, utils  # noqa: E402
from deja_lu.clustering import ClusteringParams  # noqa: E402
from deja_lu.indexes import ForwardIndex  # noqa: E402
from experiments import evaluate_clustering as ev  # noqa: E402

INDEX_NAME = re.compile(r"^(final|partial)index\((\d+),(\d+),(\d+)\)")

# Columns of the CSV: the index triplet, every clustering parameter, then the metrics.
PARAM_COLUMNS = tuple(f.name for f in dataclasses.fields(ClusteringParams))
PAIR_COLUMNS = ("threshold", "recall", "false_positive_rate", "auc", "recall_at_zero_fp")
PAIR_SCORE_COLUMNS = (("positive_scores", "q05"), ("positive_scores", "q50"), ("negative_scores", "q95"), ("negative_scores", "q100"))
PAIR_LOCALISATION_COLUMNS = ("start_error", "end_undershoot", "iou", "exact_start_error", "exact_end_error", "exact_iou")
CLUSTERING_COLUMNS = (
    "recall", "linked", "clustered", "missed", "false_positive_rate", "source_was_candidate", "recall_given_candidate",
    "negatives_source_was_candidate", "edges_to_others_per_doc", "expansion_complete",
)


def discover_indexes(corpus_dir: str) -> List[str]:
    """The complete, compact (``min_df >= 2``) indexes of a corpus directory whose
    name carries the parameter triplet (``finalindex(k,w,K)`` or
    ``partialindex(k,w,K)_<file>``), sorted by name."""
    found = []
    for path in utils.get_filtered_files(corpus_dir):
        name = os.path.basename(path)
        if not INDEX_NAME.match(name) or not os.path.isfile(os.path.join(path, indexes.META_FILE)):
            continue
        if indexes.read_meta(path)[2] >= 2:
            found.append(path)
    return found


def index_triplet(index_dir: str) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """``(k, w, K)`` from the name of an index directory, ``(None, None, None)`` if
    it does not follow the naming convention."""
    match = INDEX_NAME.match(os.path.basename(index_dir))
    return (int(match.group(2)), int(match.group(3)), int(match.group(4))) if match else (None, None, None)


def parse_grid(words: Iterable[str]) -> Dict[str, List[Any]]:
    """``param=v1,v2,...`` words into ``{param: [values]}`` (Python literals when
    possible, strings otherwise)."""
    grid: Dict[str, List[Any]] = {}
    for word in words:
        key, sep, values = word.partition("=")
        if not sep or not values:
            raise ValueError(f"expected param=v1,v2,..., got {word!r}")
        grid[key] = [_literal(v) for v in values.split(",")]
    return grid


def _literal(value: str) -> Any:
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def grid_points(grid: Dict[str, List[Any]]) -> Iterator[Dict[str, Any]]:
    """Every combination of the grid's values, as parameter dictionaries (one empty
    dictionary for an empty grid)."""
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, values))


def sweep(
    index_dirs: Sequence[str],
    test_documents: str,
    output_csv: str,
    grid: Optional[Dict[str, List[Any]]] = None,
    base: Optional[Dict[str, Any]] = None,
    levels: Sequence[str] = ("pairs", "clustering"),
    quiet: bool = False,
) -> List[Dict[str, Any]]:
    """Evaluate every grid point on every index, appending one row per evaluation to
    ``output_csv`` (created with a header if absent) and returning the rows."""
    grid, base = grid or {}, base or {}
    points = list(grid_points(grid))
    # Every parameter is a column, so that sweeps over different grids share a file.
    columns = ["index", "k", "w", "K", *PARAM_COLUMNS]
    columns += [f"pairs_{c}" for c in PAIR_COLUMNS] + [f"pairs_{a}_{b}" for a, b in PAIR_SCORE_COLUMNS]
    columns += [f"pairs_{c}_median" for c in PAIR_LOCALISATION_COLUMNS]
    columns += [f"clustering_{c}" for c in CLUSTERING_COLUMNS] + ["clustering_iou_median", "note"]
    rows: List[Dict[str, Any]] = []
    new_file = not os.path.isfile(output_csv) or os.path.getsize(output_csv) == 0
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    with open(output_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for index_dir in index_dirs:
            k, w, heads = index_triplet(index_dir)
            with ForwardIndex(index_dir) as index:
                docs, skipped = ev.load_test_docs(test_documents, index)
                if not quiet:
                    print(f"== {index_dir}: {len(docs)} test documents (skipped {skipped}), {len(points)} grid point(s)", flush=True)
                prepared = ev.PreparedCache(index)
                for point in points:
                    row: Dict[str, Any] = {"index": os.path.basename(index_dir), "k": k, "w": w, "K": heads, **base, **point, "note": ""}
                    try:
                        params = ClusteringParams(**{**base, **point})
                        row.update(params.to_dict())
                        summary = ev.evaluate(index, docs, params, levels=levels, prepared=prepared, quiet=True)
                    except (ValueError, TypeError) as error:  # e.g. head_length beyond the index's K
                        row["note"] = f"skipped: {error}"
                        if not quiet:
                            print(f"   {point}: {row['note']}", flush=True)
                    else:
                        row.update(flatten(summary))
                        if not quiet:
                            print(f"   {point}: " + ", ".join(f"{c}={_short(row.get(c))}" for c in RANKING_COLUMNS if c in row), flush=True)
                    writer.writerow(row)
                    f.flush()
                    rows.append(row)
    return rows


RANKING_COLUMNS = ("pairs_auc", "pairs_recall_at_zero_fp", "pairs_recall", "pairs_false_positive_rate", "clustering_recall", "clustering_missed", "clustering_false_positive_rate")


def flatten(summary: Dict[str, Any]) -> Dict[str, Any]:
    """The CSV columns of an evaluation summary."""
    row: Dict[str, Any] = {}
    pairs = summary.get("pairs")
    if pairs:
        row.update({f"pairs_{c}": pairs.get(c) for c in PAIR_COLUMNS})
        row.update({f"pairs_{a}_{b}": (pairs.get(a) or {}).get(b) for a, b in PAIR_SCORE_COLUMNS})
        loc = pairs.get("localisation") or {}
        row.update({f"pairs_{c}_median": (loc.get(c) or {}).get("median") for c in PAIR_LOCALISATION_COLUMNS})
    clustering = summary.get("clustering")
    if clustering:
        row.update({f"clustering_{c}": clustering.get(c) for c in CLUSTERING_COLUMNS})
        loc = clustering.get("localisation") or {}
        row["clustering_iou_median"] = (loc.get("iou") or {}).get("median")
    return row


def rank(rows: Sequence[Dict[str, Any]], by: str = "pairs_auc", top: int = 10) -> List[Dict[str, Any]]:
    """The ``top`` rows with the highest value of column ``by`` (rows without it are
    left out); ties are broken by the fewest false positives and the highest clustering recall."""
    scored = [r for r in rows if r.get(by) not in (None, "")]

    def key(r):
        return (
            float(r[by]),
            -float(r.get("pairs_false_positive_rate") or 0.0),
            -float(r.get("clustering_false_positive_rate") or 0.0),
            float(r.get("clustering_recall") or 0.0),
        )

    return sorted(scored, key=key, reverse=True)[:top]


def format_ranking(rows: Sequence[Dict[str, Any]], by: str, grid_keys: Sequence[str]) -> str:
    lines = [f"Best configurations by {by}:"]
    for r in rows:
        config = ", ".join(f"{k}={r.get(k)}" for k in grid_keys)
        metrics = ", ".join(f"{c}={_short(r.get(c))}" for c in RANKING_COLUMNS if r.get(c) not in (None, ""))
        lines.append(f"  {r['index']} (k={r['k']}, w={r['w']}) {config}: {metrics}")
    return "\n".join(lines)


def _short(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test_documents", help="JSONL file of test documents (testdocs.py), held by every index")
    parser.add_argument("output_csv", help="CSV file of results (appended to)")
    parser.add_argument("--corpus_dir", default=None, help="Directory whose finalindex(k,w,K) indexes are evaluated")
    parser.add_argument("--indexes", nargs="*", default=[], help="Index directories to evaluate")
    parser.add_argument("--grid", nargs="*", default=[], help="Grid: param=v1,v2,... words")
    parser.add_argument("--base", nargs="*", default=[], help="Other parameters: key=value words")
    parser.add_argument("--levels", default="pairs,clustering", help="Comma-separated levels (default: both)")
    parser.add_argument("--rank_by", default="pairs_auc", help="Column of the final ranking (default: pairs_auc)")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args(argv)
    index_dirs = list(args.indexes)
    if args.corpus_dir:
        index_dirs += discover_indexes(args.corpus_dir)
    if not index_dirs:
        parser.error("no index: pass --corpus_dir or --indexes")
    grid = parse_grid(args.grid)
    rows = sweep(index_dirs, args.test_documents, args.output_csv, grid, utils.parse_overrides(args.base), args.levels.split(","))
    print(format_ranking(rank(rows, args.rank_by, args.top), args.rank_by, list(grid)))


if __name__ == "__main__":
    main()
