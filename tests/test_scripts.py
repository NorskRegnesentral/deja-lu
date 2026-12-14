"""Tests of the cluster-side glue in olivia/scripts.py around the clustering: the
SLURM job array normalisation, the command-line overrides of cluster.sh, and the
index lookup / safety checks of cluster_index().
"""

import json
import os
import shutil
import sys

import pytest
import zstandard
from test_retrieval import LENGTH, SMALL_DOCS, WINDOW, write_corpus

from deja_lu import clustering, seekable, utils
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


def test_corpus_files_from_directories_and_files(tmp_path):
    corpus_dir = tmp_path / "sub"
    corpus_dir.mkdir()
    for name in ("b.jsonl.zst", "a.jsonl.gz", "test_documents.jsonl", "notes.txt", "test_documents.jsonl.lock"):
        (corpus_dir / name).write_text("")
    (corpus_dir / "partialindex(5,8,16)_b").mkdir()
    extra = tmp_path / "elsewhere" / "tests.jsonl"
    extra.parent.mkdir()
    extra.write_text("")
    # A directory contributes its corpus files in sorted order, a file itself; numbering follows.
    assert [os.path.basename(f) for f in scripts.corpus_files(str(corpus_dir))] == ["a.jsonl.gz", "b.jsonl.zst", "test_documents.jsonl"]
    files = scripts.corpus_files([str(corpus_dir), str(extra)])
    assert [os.path.basename(f) for f in files] == ["a.jsonl.gz", "b.jsonl.zst", "test_documents.jsonl", "tests.jsonl"]
    assert scripts._corpus_file_nr(3, [str(corpus_dir), str(extra)]) == str(extra)
    assert scripts.corpus_files([str(extra), str(corpus_dir)])[0] == str(extra)
    # The corpus directory is the first directory among the sources, else the file's.
    assert scripts.corpus_dir([str(extra), str(corpus_dir)]) == str(corpus_dir)
    assert scripts.corpus_dir(str(extra)) == str(extra.parent)
    with pytest.raises(ValueError, match="out of range"):
        scripts._corpus_file_nr(4, [str(corpus_dir), str(extra)])
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No .*files"):
        scripts.corpus_files(str(tmp_path / "empty"))
    with pytest.raises(ValueError, match="neither"):
        scripts.corpus_files(str(corpus_dir / "notes.txt"))
    with pytest.raises(ValueError, match="neither"):
        scripts.corpus_files("hplt")  # a bare name is no longer a corpus


def test_make_seekable_nr(tmp_path, capsys):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    data = "".join(json.dumps({"id": n, "text": " ".join(t)}) + "\n" for n, t in SMALL_DOCS).encode("utf-8")
    (corpus_dir / "a.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(data))
    (corpus_dir / "b.jsonl").write_bytes(data)
    assert scripts.make_seekable_nr(0, str(corpus_dir), n_workers=1, block_size_mb=0.001)  # 1 KiB blocks
    assert seekable.seekable_format(str(corpus_dir / "a.jsonl.zst")) == "zst"
    assert b"".join(utils.stream_lines(str(corpus_dir / "a.jsonl.zst"))) == data
    assert not scripts.make_seekable_nr(0, str(corpus_dir), n_workers=1)  # already done
    assert not scripts.make_seekable_nr(1, str(corpus_dir), n_workers=1)  # a plain file
    assert "nothing to do" in capsys.readouterr().out
    with pytest.raises(ValueError, match="out of range"):
        scripts.make_seekable_nr(2, str(corpus_dir))


def test_index_file_defaults_to_the_current_winnowing_parameters(tmp_path):
    corpus = write_corpus(tmp_path / "corpus.jsonl", SMALL_DOCS)
    scripts.index_file(corpus, n_workers=1, nb_heads=K, min_length=None)
    index_dir = tmp_path / f"partialindex(5,8,{K})_corpus"
    assert index_dir.is_dir()
    with ForwardIndex(str(index_dir)) as index:
        assert (index.get_metadata()["length"], index.get_metadata()["window_size"]) == (5, 8)
        assert index.min_df == 2 and index.num_documents == len(SMALL_DOCS)


def test_index_file_nr_over_several_sources_and_merge_index_in_place(tmp_path):
    """A corpus made of a directory and a file kept elsewhere: without index_dir the
    per-file indexes land next to each file, and merge_index merges what it finds in
    the directory it is given."""
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    write_corpus(corpus_dir / "part.jsonl", SMALL_DOCS[:6])
    write_corpus(corpus_dir / "other.jsonl", SMALL_DOCS[6:8])
    extra = write_corpus(tmp_path / "tests.jsonl", SMALL_DOCS[8:])
    sources = [str(corpus_dir), extra]
    for file_nr in range(3):
        scripts.index_file_nr(file_nr, sources, LENGTH, WINDOW, n_workers=1, nb_heads=K, compact_index=False, min_length=None)
    assert (corpus_dir / f"partialindex({LENGTH},{WINDOW},{K})_part").is_dir()
    assert (corpus_dir / f"partialindex({LENGTH},{WINDOW},{K})_other").is_dir()
    assert (tmp_path / f"partialindex({LENGTH},{WINDOW},{K})_tests").is_dir()
    scripts.merge_index(str(corpus_dir / f"partialindex({LENGTH},{WINDOW},{K})_*"), n_workers=1, delete_partial_indexes_after_merge=False)
    assert (corpus_dir / f"partialindex({LENGTH},{WINDOW},{K})_part").is_dir()  # kept on request
    final = corpus_dir / f"finalindex({LENGTH},{WINDOW},{K})"
    with ForwardIndex(str(final)) as index:
        assert index.num_documents == 8 and index.min_df == 2  # the two indexes of the directory
        assert sorted(index.doc_name(d) for d in range(index.num_documents)) == sorted(n for n, _ in SMALL_DOCS[:8])
    assert scripts._compact_index_dir(str(final)) == str(final)
    # A plain directory stands for its partialindex*; an explicit output directory and a
    # mergeable merged index; several patterns; nothing for other parameters.
    scripts.merge_index(
        str(corpus_dir), output_dir=str(tmp_path / "merged"), n_workers=1, compact_index=False, delete_partial_indexes_after_merge=False
    )
    with ForwardIndex(str(tmp_path / "merged")) as index:
        assert index.num_documents == 8 and index.min_df == 1
    both = [str(corpus_dir / f"partialindex({LENGTH},{WINDOW},{K})_part"), str(tmp_path / "partialindex*_tests")]
    scripts.merge_index(both, output_dir=str(tmp_path / "both"), n_workers=1)
    with ForwardIndex(str(tmp_path / "both")) as index:
        assert index.num_documents == 8 and sorted(index.doc_name(d) for d in range(8)) == sorted(n for n, _ in SMALL_DOCS[:6] + SMALL_DOCS[8:])
    # By default the merged indexes are deleted, and only those.
    assert not (corpus_dir / f"partialindex({LENGTH},{WINDOW},{K})_part").exists()
    assert not (tmp_path / f"partialindex({LENGTH},{WINDOW},{K})_tests").exists()
    assert (corpus_dir / f"partialindex({LENGTH},{WINDOW},{K})_other").is_dir()
    with pytest.raises(ValueError, match="No complete index"):
        scripts.merge_index(str(corpus_dir / f"partialindex({LENGTH + 1},{WINDOW},{K})_*"), n_workers=1)
    with pytest.raises(ValueError, match="No complete index"):
        scripts.merge_index(extra, n_workers=1)
    # Matches of different parameters cannot be named by default (the copy is the only
    # other index left in corpus_dir: _part was deleted by the merge above).
    other = corpus_dir / f"partialindex({LENGTH},{WINDOW},{K})_other"
    shutil.copytree(other, corpus_dir / f"partialindex({LENGTH},{WINDOW + 1},{K})_other")
    with pytest.raises(ValueError, match="parameter triplets"):
        scripts.merge_index(str(corpus_dir / "partialindex*"), n_workers=1)
    assert other.is_dir() and (corpus_dir / f"partialindex({LENGTH},{WINDOW + 1},{K})_other").is_dir()  # nothing deleted


def test_index_dir_gathers_the_per_file_indexes(tmp_path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    write_corpus(corpus_dir / "part.jsonl", SMALL_DOCS[:6])
    extra = write_corpus(tmp_path / "tests.jsonl", SMALL_DOCS[6:])
    sources, index_dir = [str(corpus_dir), extra], str(tmp_path / "indexes" / "small")
    assert scripts._index_dir("/data/x.jsonl.zst", 5, 8, 16, index_dir="/idx") == "/idx/partialindex(5,8,16)_x"
    for file_nr in range(2):
        scripts.index_file_nr(file_nr, sources, LENGTH, WINDOW, n_workers=1, nb_heads=K, compact_index=False, index_dir=index_dir, min_length=None)
    assert sorted(os.listdir(index_dir)) == [f"partialindex({LENGTH},{WINDOW},{K})_part", f"partialindex({LENGTH},{WINDOW},{K})_tests"]
    assert not any(name.startswith("partialindex") for name in os.listdir(corpus_dir))
    with pytest.raises(ValueError, match="No complete index"):
        scripts.merge_index(str(corpus_dir / "partialindex*"), n_workers=1)
    scripts.merge_index(os.path.join(index_dir, "partialindex*"), n_workers=1)
    final = os.path.join(index_dir, f"finalindex({LENGTH},{WINDOW},{K})")
    assert os.listdir(index_dir) == [f"finalindex({LENGTH},{WINDOW},{K})"]  # the partial indexes are gone
    with ForwardIndex(final) as index:
        assert index.num_documents == len(SMALL_DOCS) and index.min_df == 2
    assert scripts._compact_index_dir(final) == final
    # Two corpus files of the same name cannot share an index directory.
    other = tmp_path / "other"
    other.mkdir()
    clash = write_corpus(other / "part.jsonl", SMALL_DOCS[:2])
    with pytest.raises(ValueError, match="share the index directory"):
        scripts.index_file_nr(0, sources + [clash], LENGTH, WINDOW, n_workers=1, nb_heads=K, index_dir=index_dir, min_length=None)


@pytest.fixture
def work_path(tmp_path):
    """A corpus directory 'small' holding one complete final index."""
    corpus_dir = tmp_path / "small"
    corpus_dir.mkdir()
    corpus = write_corpus(corpus_dir / "corpus.jsonl", SMALL_DOCS)
    build_index(corpus, str(corpus_dir / f"partialindex({LENGTH},{WINDOW},{K})_corpus"), LENGTH, WINDOW, n_workers=1, nb_heads=K).close()
    return tmp_path


def test_clustering_dir_is_named_after_the_index():
    assert scripts.clustering_dir("/data/hplt/finalindex(5,8,16)") == "/data/hplt/clustering(5,8,16)"
    assert scripts.clustering_dir("/data/finalindex(5,8,16)_hplt_nno/") == "/data/clustering(5,8,16)_hplt_nno"
    assert scripts.clustering_dir("/data/hplt/partialindex(5,8,16)_5_1") == "/data/hplt/clustering(5,8,16)_5_1"
    assert scripts.clustering_dir("/data/my_index") == "/data/clustering_my_index"


def test_cluster_index(work_path, no_array):
    corpus_dir = work_path / "small"
    index_dir = corpus_dir / f"partialindex({LENGTH},{WINDOW},{K})_corpus"
    with pytest.raises(ValueError, match="neither an index"):
        scripts.cluster_index(str(work_path), n_workers=1)
    with pytest.raises(ValueError, match="not a directory"):
        scripts.cluster_index(str(corpus_dir / "corpus.jsonl"), n_workers=1)

    # The index directory itself, or the directory holding it alone; default output next to it.
    scripts.cluster_index(str(index_dir), n_workers=1, min_fragment_length=120.0, omega=3, range_size=3)
    out = corpus_dir / f"clustering({LENGTH},{WINDOW},{K})_corpus"
    params = clustering.read_params(str(out))
    assert (params.min_fragment_length, params.omega, params.range_size) == (120.0, 3, 3)
    assert len(clustering.completed_ranges(str(out))) == -(-len(SMALL_DOCS) // 3)
    assert scripts._compact_index_dir(str(corpus_dir)) == str(index_dir)
    elsewhere = work_path / "edges" / "run1"
    scripts.cluster_index(str(corpus_dir), str(elsewhere), n_workers=1, min_fragment_length=120.0, omega=3, range_size=3)
    assert clustering.read_params(str(elsewhere)) == params
    assert clustering.read_edges(str(elsewhere)).tolist() == clustering.read_edges(str(out)).tolist()

    # Two indexes in a directory are ambiguous; an index keeping every fingerprint is refused.
    full = corpus_dir / f"finalindex({LENGTH},{WINDOW},{K})"
    corpus = write_corpus(work_path / "small" / "again.jsonl", SMALL_DOCS)
    build_index(corpus, str(full), LENGTH, WINDOW, n_workers=1, nb_heads=K, compact_index=False).close()
    with pytest.raises(ValueError, match="Several indexes"):
        scripts.cluster_index(str(corpus_dir), n_workers=1)
    with pytest.raises(ValueError, match="min_df = 1"):
        scripts.cluster_index(str(full), n_workers=1)

    with pytest.raises(TypeError):  # unknown parameter
        scripts.cluster_index(str(index_dir), n_workers=1, min_vote=3)


def test_cluster_index_fresh_refused_in_array(work_path, monkeypatch):
    set_array(monkeypatch, task=0, lo=0, hi=1)
    index_dir = work_path / "small" / f"partialindex({LENGTH},{WINDOW},{K})_corpus"
    with pytest.raises(ValueError, match="fresh"):
        scripts.cluster_index(str(index_dir), n_workers=1, fresh=True)
    assert not os.path.exists(scripts.clustering_dir(str(index_dir)))
