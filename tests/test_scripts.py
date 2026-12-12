"""Tests of the cluster-side glue in olivia/scripts.py around the clustering: the
SLURM job array normalisation, the command-line overrides of cluster.sh, and the
index lookup / safety checks of cluster_index().
"""

import os
import sys

import pytest
from test_retrieval import LENGTH, SMALL_DOCS, WINDOW, write_corpus

from deja_lu import clustering
from deja_lu.index_builder import build_index
from deja_lu.indexes import ForwardIndex

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "olivia"))
import scripts  # noqa: E402

K = 3  # head length of the test indexes
ARRAY_VARS = ("SLURM_ARRAY_TASK_ID", "SLURM_ARRAY_TASK_MIN", "SLURM_ARRAY_TASK_MAX", "SLURM_ARRAY_TASK_COUNT")


def set_array(monkeypatch, task, lo, hi, count=None):
    for var, value in zip(ARRAY_VARS, (task, lo, hi, hi - lo + 1 if count is None else count)):
        monkeypatch.setenv(var, str(value))


@pytest.fixture
def no_array(monkeypatch):
    for var in ARRAY_VARS:
        monkeypatch.delenv(var, raising=False)


def test_slurm_array_job(monkeypatch, no_array):
    assert scripts._slurm_array_job() == (0, 1)
    set_array(monkeypatch, task=0, lo=0, hi=9)
    assert scripts._slurm_array_job() == (0, 10)
    set_array(monkeypatch, task=4, lo=1, hi=10)  # --array=1-10 is normalised to [0, 10)
    assert scripts._slurm_array_job() == (3, 10)
    set_array(monkeypatch, task=4, lo=0, hi=8, count=5)  # --array=0-8:2 would skip ranges
    with pytest.raises(ValueError, match="contiguous"):
        scripts._slurm_array_job()


def test_parse_overrides():
    assert scripts.parse_overrides([]) == {}
    assert scripts.parse_overrides(["fresh", "min_votes=3", "seeds=all", "min_probability=0.7", "rarity_weighted=True"]) == {
        "fresh": True, "min_votes": 3, "seeds": "all", "min_probability": 0.7, "rarity_weighted": True,
    }


def test_index_dir_names_the_parameter_triplet():
    assert scripts._index_dir("/data/hplt/5_2.ab.jsonl.zst", 5, 6, 16) == "/data/hplt/partialindex(5,6,16)_5_2.ab"
    assert scripts._index_dir("/data/hplt/5_2.ab.jsonl", 4, 8, 3, stop_after=100) == "/data/hplt/partialindex(4,8,3)_5_2.ab-first100"


def test_corpus_files_include_plain_jsonl(tmp_path, monkeypatch):
    monkeypatch.setattr(scripts, "WORK_PATH", str(tmp_path))
    corpus_dir = tmp_path / "sub"
    corpus_dir.mkdir()
    for name in ("b.jsonl.zst", "a.jsonl.gz", "test_documents.jsonl", "notes.txt", "test_documents.jsonl.lock"):
        (corpus_dir / name).write_text("")
    (corpus_dir / "partialindex(5,8,16)_b").mkdir()
    assert [os.path.basename(f) for f in scripts._corpus_files("sub")] == ["a.jsonl.gz", "b.jsonl.zst", "test_documents.jsonl"]
    assert scripts._corpus_file_nr(2, "sub").endswith("test_documents.jsonl")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No .*files"):
        scripts._corpus_files("empty")


def test_index_file_defaults_to_the_current_winnowing_parameters(tmp_path):
    corpus = write_corpus(tmp_path / "corpus.jsonl", SMALL_DOCS)
    scripts.index_file(corpus, n_workers=1, nb_heads=K, min_length=None)
    index_dir = tmp_path / f"partialindex(5,8,{K})_corpus"
    assert index_dir.is_dir()
    with ForwardIndex(str(index_dir)) as index:
        assert (index.get_metadata()["length"], index.get_metadata()["window_size"]) == (5, 8)
        assert index.min_df == 2 and index.num_documents == len(SMALL_DOCS)


@pytest.fixture
def work_path(tmp_path, monkeypatch):
    """A WORK_PATH with a corpus subdir 'small' holding one complete final index."""
    monkeypatch.setattr(scripts, "WORK_PATH", str(tmp_path))
    corpus_dir = tmp_path / "small"
    corpus_dir.mkdir()
    corpus = write_corpus(corpus_dir / "corpus.jsonl", SMALL_DOCS)
    build_index(corpus, str(corpus_dir / f"partialindex({LENGTH},{WINDOW},{K})_corpus"), LENGTH, WINDOW, n_workers=1, nb_heads=K).close()
    return tmp_path


def test_cluster_index(work_path, no_array):
    corpus_dir = work_path / "small"
    with pytest.raises(ValueError, match="No index"):
        scripts.cluster_index("small", length=LENGTH + 1, window_size=WINDOW, n_workers=1, nb_heads=K)

    # A single complete index built by index_file() stands in for finalindex.
    scripts.cluster_index("small", LENGTH, WINDOW, n_workers=1, nb_heads=K, min_fragment_length=120.0, omega=3, range_size=3)
    out = corpus_dir / f"clustering({LENGTH},{WINDOW},{K})"
    params = clustering.read_params(str(out))
    assert (params.min_fragment_length, params.omega, params.range_size) == (120.0, 3, 3)
    assert len(clustering.completed_ranges(str(out))) == -(-len(SMALL_DOCS) // 3)

    # finalindex, once there, takes precedence over the per-file indexes.
    full = corpus_dir / f"finalindex({LENGTH},{WINDOW},{K})"
    (corpus_dir / f"partialindex({LENGTH},{WINDOW},{K})_corpus").rename(full)
    assert scripts._final_index_dir("small", LENGTH, WINDOW, K) == str(full)

    # An index keeping every fingerprint is not enough for the clustering.
    corpus = write_corpus(work_path / "small" / "again.jsonl", SMALL_DOCS)
    build_index(corpus, str(full), LENGTH, WINDOW, n_workers=1, nb_heads=K, compact_index=False, delete_existing=True).close()
    with pytest.raises(ValueError, match="min_df = 1"):
        scripts.cluster_index("small", LENGTH, WINDOW, n_workers=1, nb_heads=K)

    with pytest.raises(TypeError):  # unknown parameter
        scripts.cluster_index("small", LENGTH, WINDOW, n_workers=1, nb_heads=K, min_vote=3)


def test_cluster_index_fresh_refused_in_array(work_path, monkeypatch):
    set_array(monkeypatch, task=0, lo=0, hi=1)
    with pytest.raises(ValueError, match="fresh"):
        scripts.cluster_index("small", LENGTH, WINDOW, n_workers=1, nb_heads=K, fresh=True)
    assert not (work_path / "small" / f"clustering({LENGTH},{WINDOW},{K})").exists()
