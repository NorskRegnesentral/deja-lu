"""Tests of experiments/evaluate_clustering.py on a synthetic corpus with test
documents of known outcome: positives holding a lightly edited passage of a corpus
document between paddings of unrelated text, negatives sharing nothing with their
source."""

import json
import os
import sys

import numpy as np
import pytest
from test_retrieval import CHARS_PER_TOKEN, LENGTH, WINDOW, pseudo_words

from deja_lu.clustering import ClusteringParams
from deja_lu.index_builder import build_index
from deja_lu.indexes import ForwardIndex

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import evaluate_clustering as ev  # noqa: E402

K = 3
PARAMS = ClusteringParams(min_fragment_length=120.0, omega=3, batch_size=2, range_size=3)
N_SOURCES = 8


def build_test_set(rng):
    """Corpus documents ``src-i`` of 300 tokens, and test documents: one positive per
    source (``src-i-pos``: its tokens 50:150 with one word changed, padded on both
    sides), a second positive of source 0 (``src-0-bis``), and one negative per
    source (``src-i-neg``, random text)."""
    sources = [(f"src-{i}", pseudo_words(rng, 300)) for i in range(N_SOURCES)]
    test_docs = []

    def positive(name, source_name, tokens):
        passage = list(tokens[50:150])
        passage[50] = "edited"
        before, after = " ".join(pseudo_words(rng, 40)), " ".join(pseudo_words(rng, 60))
        text = " ".join([before, " ".join(passage), after])
        start = len(before) + 1
        return {
            "id": name, "type": "positive", "source_doc_id": source_name, "text": text,
            "passage_span": [start, start + len(" ".join(passage))], "padding_doc_ids": ["pad-b", "pad-a"],
            "oracle_score": 650.0, "fragment_length": 700, "nb_edits": 1,
        }

    for name, tokens in sources:
        test_docs.append(positive(f"{name}-pos", name, tokens))
        test_docs.append({"id": f"{name}-neg", "type": "negative", "source_doc_id": name, "text": " ".join(pseudo_words(rng, 300))})
    test_docs.append(positive("src-0-bis", "src-0", sources[0][1]))
    # A test document whose source is not in the corpus, and one of unknown type.
    test_docs.append({"id": "orphan-pos", "type": "positive", "source_doc_id": "missing", "text": " ".join(pseudo_words(rng, 100)), "passage_span": [0, 10]})
    test_docs.append({"id": "odd", "type": "other", "source_doc_id": "src-1", "text": "x y z"})
    return sources, test_docs


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("eval")
    sources, test_docs = build_test_set(np.random.default_rng(7))
    corpus = root / "corpus.jsonl"
    with open(corpus, "w", encoding="utf-8") as f:
        for name, tokens in sources:
            f.write(json.dumps({"id": name, "text": " ".join(tokens)}) + "\n")
        for doc in test_docs:
            f.write(json.dumps(doc) + "\n")
    test_file = root / "test_documents.jsonl"
    with open(test_file, "w", encoding="utf-8") as f:
        for doc in test_docs:
            f.write(json.dumps(doc) + "\n")
    index_dir = str(root / "index")
    build_index(str(corpus), index_dir, LENGTH, WINDOW, n_workers=1, nb_heads=K).close()
    return index_dir, str(test_file), test_docs


def test_passage_span_and_helpers():
    doc = {"text": "aa bb PASSAGE cc", "before": [{"added": "aa"}, {"added": "bb"}], "after": [{"added": "cc"}]}
    assert ev.passage_span(doc) == (6, 13) and doc["text"][6:13] == "PASSAGE"
    assert ev.passage_span({"text": "PASSAGE", "before": [], "after": []}) == (0, 7)
    # The recorded span takes precedence; without any span information, no guess.
    assert ev.passage_span({**doc, "passage_span": [3, 13]}) == (3, 13)
    assert ev.passage_span({"id": "x", "text": "PASSAGE", "passage_span": [0, 7]}) == (0, 7)
    with pytest.raises(ValueError, match="x-pos"):
        ev.passage_span({"id": "x-pos", "text": "PASSAGE"})
    assert ev._iou((0, 10), (5, 15)) == pytest.approx(5 / 15)
    assert ev._iou((0, 10), (20, 30)) == 0.0
    assert ev.auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert ev.auc(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 0.0
    assert ev.auc(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.5
    assert ev.auc(np.array([]), np.array([1.0])) is None
    loc = ev.localisation({"start": 110, "end": 180}, (100, 200))
    assert (loc["start_error"], loc["end_undershoot"]) == (10, 20) and loc["iou"] == pytest.approx(70 / 100)
    assert set(loc) == {"start_error", "end_undershoot", "iou"}
    loc = ev.localisation({"start": 110, "end": 180, "exact_start": 95, "exact_end": 200}, (100, 200))
    assert (loc["exact_start_error"], loc["exact_end_error"]) == (-5, 0) and loc["exact_iou"] == pytest.approx(100 / 105)


def test_load_test_docs_resolves_ids_and_skips_the_rest(setup):
    index_dir, test_file, test_docs = setup
    with ForwardIndex(index_dir) as index:
        docs, skipped = ev.load_test_docs(test_file, index)
        assert skipped == {"not_indexed": 1, "unknown_type": 1}
        assert len(docs) == 2 * N_SOURCES + 1
        by_name = {d.name: d for d in docs}
        pos = by_name["src-3-pos"]
        assert pos.label == "positive" and pos.source_name == "src-3"
        assert index.doc_name(pos.doc_id) == "src-3-pos" and index.doc_name(pos.source_id) == "src-3"
        assert pos.span == (40 * CHARS_PER_TOKEN, 40 * CHARS_PER_TOKEN + 100 * CHARS_PER_TOKEN - 1)
        assert pos.oracle_score == 650.0 and pos.nb_edits == 1
        assert by_name["src-3-neg"].span is None


def test_pairs_separate_positives_from_negatives_and_locate_the_passage(setup):
    index_dir, test_file, _ = setup
    with ForwardIndex(index_dir) as index:
        docs, _ = ev.load_test_docs(test_file, index)
        summary, records = ev.evaluate_pairs(index, docs, PARAMS)
    assert (summary["n_positives"], summary["n_negatives"]) == (N_SOURCES + 1, N_SOURCES)
    assert summary["recall"] == 1.0 and summary["false_positive_rate"] == 0.0
    assert summary["auc"] == 1.0 and summary["recall_at_zero_fp"] == 1.0
    assert summary["negative_scores"]["q100"] == 0.0 and summary["negatives_with_chain"] == 0.0
    assert summary["positive_scores"]["q00"] > summary["threshold"] > 0
    loc = summary["localisation"]
    assert loc["n"] == N_SOURCES + 1
    # The recorded span starts at or after the passage and stops short of its end,
    # by at most the window of k-grams not selected; settled against the texts,
    # the exact span is the passage itself (the padding words differ from the source).
    tolerance = (LENGTH + WINDOW) * CHARS_PER_TOKEN
    assert 0 <= loc["start_error"]["q05"] and loc["start_error"]["q95"] <= tolerance
    assert 0 <= loc["end_undershoot"]["q05"] and loc["end_undershoot"]["q95"] <= tolerance
    assert loc["span_inside_truth"] == 1.0 and loc["iou"]["median"] > 0.8
    assert loc["exact_start_error"]["median"] == 0 and loc["exact_end_error"]["median"] == 0
    assert loc["exact_iou"]["median"] == 1.0 and loc["exact_span_equals_truth"] >= 0.8 and loc["exact_span_inside_truth"] >= 0.8
    for r in records:
        assert (r["detected"], r["probability"] > 0.5) == ((r["type"] == "positive"),) * 2
        if r["type"] == "positive":
            c = r["chain"]
            assert c["exact_start"] <= c["start"] < c["end"] <= c["exact_end"]
            assert c["source_start"] >= 50 * CHARS_PER_TOKEN and c["source_end"] <= 150 * CHARS_PER_TOKEN
            assert c["source_exact_start"] <= c["source_start"] and c["source_exact_end"] >= c["source_end"]
        else:
            assert r["chain"] is None and r["score"] == 0.0


def test_clustering_links_positives_to_their_source(setup):
    index_dir, test_file, _ = setup
    with ForwardIndex(index_dir) as index:
        docs, _ = ev.load_test_docs(test_file, index)
        summary, records = ev.evaluate_clustering(index, docs, PARAMS)
    assert summary["false_positive_rate"] == 0.0 and summary["missed"] == 0.0 and summary["recall"] == 1.0
    assert summary["linked"] + summary["clustered"] == pytest.approx(1.0)
    assert summary["source_was_candidate"] == 1.0 and summary["negatives_source_was_candidate"] == 0.0
    assert summary["expansion_complete"]
    by_name = {r["id"]: r for r in records}
    # The two positives of src-0 and src-0 itself form a star around their smallest id:
    # the one of the two positives that is not linked to src-0 is clustered with it
    # through the other.
    bis, pos = by_name["src-0-bis"], by_name["src-0-pos"]
    assert {bis["outcome"], pos["outcome"]} <= {"linked", "clustered"}
    assert "linked" in {bis["outcome"], pos["outcome"]}
    assert bis["same_cluster"] and pos["same_cluster"]
    for name in (f"src-{i}-pos" for i in range(1, N_SOURCES)):
        r = by_name[name]
        assert r["outcome"] == "linked" and r["n_edges_to_others"] == 0 and r["score"] > 0
        assert r["localisation"]["iou"] > 0.8 and r["localisation"]["exact_iou"] > 0.8
        (edge,) = r["edges"]
        assert {edge["doc1"], edge["doc2"]} == {name, r["source_doc_id"]}
    for name in (f"src-{i}-neg" for i in range(N_SOURCES)):
        assert by_name[name]["outcome"] == "clean" and by_name[name]["n_edges"] == 0
        assert not by_name[name]["same_cluster"]


def test_padding_edges_do_not_join_clusters():
    def doc(doc_id, source_id, span):
        return ev.TestDoc(f"t{doc_id}", "positive", f"s{source_id}", doc_id, source_id, span)

    fields = ("doc1", "doc2", "doc1_start", "doc1_end", "doc2_start", "doc2_end")
    # Positives 10 and 11 (passages at 100:200) share padding at 0:50; 10 is linked to
    # its source 1 through corpus document 5, 11 to its source 2 off its passage only.
    tests = {10: doc(10, 1, (100, 200)), 11: doc(11, 2, (100, 200))}
    edges = np.array(
        [(10, 11, 0, 50, 0, 50), (5, 10, 0, 100, 100, 200), (1, 5, 0, 100, 0, 100), (2, 11, 0, 30, 10, 40)],
        dtype=[(f, np.int64) for f in fields],
    )
    find = ev._cluster_finder(edges, tests)
    assert find(10) == find(1) == find(5)
    assert find(11) != find(10) and find(11) != find(2)


def test_evaluate_writes_summary_and_records(setup, tmp_path, capsys):
    index_dir, test_file, _ = setup
    out = tmp_path / "eval"
    summary = ev.evaluate(index_dir, test_file, PARAMS, str(out))
    assert summary["params"] == PARAMS.to_dict() and summary["index_metadata"]["length"] == LENGTH
    assert summary["pairs"]["recall"] == 1.0 and summary["clustering"]["missed"] == 0.0
    with open(out / "summary.json", encoding="utf-8") as f:
        assert json.load(f) == json.loads(json.dumps(summary))
    with open(out / "results.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert {r["level"] for r in rows} == {"pairs", "clustering"}
    assert len(rows) == 2 * (2 * N_SOURCES + 1)
    printed = capsys.readouterr().out
    assert "Pairs:" in printed and "Clustering:" in printed and "recall 100.0%" in printed
    # Only one level, through the command line, with a parameter override.
    ev.main([index_dir, test_file, "--levels", "pairs", "--out_dir", str(tmp_path / "cli"), "min_fragment_length=120.0", "omega=3"])
    with open(tmp_path / "cli" / "summary.json", encoding="utf-8") as f:
        cli = json.load(f)
    assert "clustering" not in cli and cli["params"]["omega"] == 3 and cli["pairs"]["recall"] == 1.0
