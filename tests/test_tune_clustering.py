"""Tests of experiments/tune_clustering.py: index discovery, grids, and a sweep over
two small indexes with different winnowing parameters."""

import csv
import json
import os
import sys

import numpy as np
import pytest
from test_evaluate_clustering import PARAMS, build_test_set

from deja_lu.index_builder import build_index

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import tune_clustering as tune  # noqa: E402

K = 3


@pytest.fixture(scope="module")
def corpus_dir(tmp_path_factory):
    """A corpus directory with two compact indexes of different (k, w), a mergeable
    index (to be ignored) and the test documents."""
    root = tmp_path_factory.mktemp("tune")
    sources, test_docs = build_test_set(np.random.default_rng(11))
    corpus = root / "corpus.jsonl"
    with open(corpus, "w", encoding="utf-8") as f:
        for name, tokens in sources:
            f.write(json.dumps({"id": name, "text": " ".join(tokens)}) + "\n")
        for doc in test_docs:
            f.write(json.dumps(doc) + "\n")
    with open(root / "test_documents.jsonl", "w", encoding="utf-8") as f:
        for doc in test_docs:
            f.write(json.dumps(doc) + "\n")
    for k, w in ((4, 6), (5, 8)):
        build_index(str(corpus), str(root / f"finalindex({k},{w},{K})"), k, w, n_workers=1, nb_heads=K).close()
    build_index(str(corpus), str(root / f"partialindex(4,6,{K})_corpus"), 4, 6, n_workers=1, nb_heads=K, compact_index=False).close()
    (root / "clustering(4,6,3)").mkdir()
    return root


def test_discover_indexes_and_triplets(corpus_dir):
    found = tune.discover_indexes(str(corpus_dir))
    assert [os.path.basename(d) for d in found] == [f"finalindex(4,6,{K})", f"finalindex(5,8,{K})"]
    assert tune.index_triplet(found[1]) == (5, 8, K)
    assert tune.index_triplet("/x/partialindex(4,6,16)_5_1.cc") == (4, 6, 16)
    assert tune.index_triplet("/x/my_index") == (None, None, None)


def test_parse_grid_and_points():
    grid = tune.parse_grid(["edit_rate=0.05,0.2", "seeds=window,all", "min_votes=2"])
    assert grid == {"edit_rate": [0.05, 0.2], "seeds": ["window", "all"], "min_votes": [2]}
    points = list(tune.grid_points(grid))
    assert len(points) == 4 and points[0] == {"edit_rate": 0.05, "seeds": "window", "min_votes": 2}
    assert list(tune.grid_points({})) == [{}]
    with pytest.raises(ValueError):
        tune.parse_grid(["edit_rate"])


def test_sweep_writes_one_row_per_index_and_point(corpus_dir, tmp_path):
    out = tmp_path / "results.csv"
    grid = {"edit_rate": [0.05, 0.2], "min_probability": [0.5, 0.9]}
    base = {k: v for k, v in PARAMS.to_dict().items() if k not in grid}
    rows = tune.sweep(tune.discover_indexes(str(corpus_dir)), str(corpus_dir / "test_documents.jsonl"), str(out), grid, base, quiet=True)
    assert len(rows) == 2 * 4
    with open(out, newline="", encoding="utf-8") as f:
        written = list(csv.DictReader(f))
    assert len(written) == 8 and written[0]["index"] == f"finalindex(4,6,{K})" and written[-1]["w"] == "8"
    for row in rows:
        assert row["note"] == ""
        assert float(row["pairs_recall"]) == 1.0 and float(row["pairs_false_positive_rate"]) == 0.0
        assert float(row["pairs_auc"]) == 1.0 and float(row["clustering_missed"]) == 0.0
        assert row["pairs_threshold"] > 0 and row["pairs_positive_scores_q50"] > row["pairs_threshold"]
    # A stricter tolerance raises the threshold on the same index.
    by = {(r["index"], r["edit_rate"], r["min_probability"]): r for r in rows}
    idx = f"finalindex(5,8,{K})"
    assert by[(idx, 0.05, 0.5)]["pairs_threshold"] > by[(idx, 0.2, 0.5)]["pairs_threshold"]
    assert by[(idx, 0.05, 0.9)]["pairs_threshold"] > by[(idx, 0.05, 0.5)]["pairs_threshold"]
    # Rows append across runs; an invalid point is noted, not fatal.
    more = tune.sweep(tune.discover_indexes(str(corpus_dir))[:1], str(corpus_dir / "test_documents.jsonl"), str(out), {"min_votes": [2, 0]}, base, levels=("pairs",), quiet=True)
    assert [r["note"] for r in more] == ["", "skipped: min_votes must be positive"]
    assert more[0].get("clustering_linked") is None and float(more[0]["pairs_recall"]) == 1.0
    with open(out, newline="", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 10
    ranking = tune.rank(rows, "pairs_auc", top=3)
    assert len(ranking) == 3 and all(r["pairs_auc"] == 1.0 for r in ranking)
    text = tune.format_ranking(ranking, "pairs_auc", list(grid))
    assert "edit_rate=" in text and "pairs_auc=1.000" in text


def test_main_runs_a_sweep(corpus_dir, tmp_path, capsys):
    out = tmp_path / "cli.csv"
    tune.main([
        str(corpus_dir / "test_documents.jsonl"), str(out), "--corpus_dir", str(corpus_dir),
        "--grid", "omega=3,5", "--base", "min_fragment_length=120.0", "batch_size=2", "--levels", "pairs", "--rank_by", "pairs_recall",
    ])
    with open(out, newline="", encoding="utf-8") as f:
        written = list(csv.DictReader(f))
    assert len(written) == 4 and {r["omega"] for r in written} == {"3", "5"}
    assert "Best configurations by pairs_recall" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        tune.main([str(corpus_dir / "test_documents.jsonl"), str(out)])
