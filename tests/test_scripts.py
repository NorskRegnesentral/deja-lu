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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "olivia"))
import scripts  # noqa: E402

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


@pytest.fixture
def work_path(tmp_path, monkeypatch):
    """A WORK_PATH with a corpus subdir 'small' holding one complete final index."""
    monkeypatch.setattr(scripts, "WORK_PATH", str(tmp_path))
    corpus_dir = tmp_path / "small"
    corpus_dir.mkdir()
    corpus = write_corpus(corpus_dir / "corpus.jsonl", SMALL_DOCS)
    build_index(corpus, str(corpus_dir / f"partialindex({LENGTH},{WINDOW})_corpus"), LENGTH, WINDOW, n_workers=1, heads=3).close()
    return tmp_path


def test_cluster_index(work_path, no_array):
    corpus_dir = work_path / "small"
    with pytest.raises(ValueError, match="No index"):
        scripts.cluster_index("small", length=LENGTH + 1, window_size=WINDOW, n_workers=1)

    # A single complete index built by index_file() stands in for finalindex.
    scripts.cluster_index("small", LENGTH, WINDOW, n_workers=1, min_fragment_length=120.0, omega=3, range_size=3)
    out = corpus_dir / f"clustering({LENGTH},{WINDOW})"
    params = clustering.read_params(str(out))
    assert (params.min_fragment_length, params.omega, params.range_size) == (120.0, 3, 3)
    assert len(clustering.completed_ranges(str(out))) == -(-len(SMALL_DOCS) // 3)

    # finalindex, once there, takes precedence over the per-file indexes.
    full = corpus_dir / f"finalindex({LENGTH},{WINDOW})"
    (corpus_dir / f"partialindex({LENGTH},{WINDOW})_corpus").rename(full)
    assert scripts._final_index_dir("small", LENGTH, WINDOW) == str(full)

    # A partial index is not enough for the clustering.
    corpus = write_corpus(work_path / "small" / "again.jsonl", SMALL_DOCS)
    build_index(corpus, str(full), LENGTH, WINDOW, n_workers=1, heads=3, partial=True, delete_existing=True).close()
    with pytest.raises(ValueError, match="partial"):
        scripts.cluster_index("small", LENGTH, WINDOW, n_workers=1)

    with pytest.raises(TypeError):  # unknown parameter
        scripts.cluster_index("small", LENGTH, WINDOW, n_workers=1, min_vote=3)


def test_cluster_index_fresh_refused_in_array(work_path, monkeypatch):
    set_array(monkeypatch, task=0, lo=0, hi=1)
    with pytest.raises(ValueError, match="fresh"):
        scripts.cluster_index("small", LENGTH, WINDOW, n_workers=1, fresh=True)
    assert not (work_path / "small" / f"clustering({LENGTH},{WINDOW})").exists()
