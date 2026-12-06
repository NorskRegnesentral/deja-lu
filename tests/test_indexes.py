"""Round-trip tests for deja_lu.indexes.DiskBasedDoubleIndex on a toy corpus."""

import numpy as np
import pytest

from deja_lu import winnower
from deja_lu.indexes import FORWARD_DTYPE, DiskBasedDoubleIndex

# Toy corpus: fingerprint hashes are arbitrary uint64 values; H[2] is shared by all
# documents, H[1] occurs twice in doc 0, H[3] occurs in no document.
H = np.array([0x1000, 0x2000, 0x3000, 0x4000, 0x5000], dtype=np.uint64)
DOCS = {
    "doc-a": [(H[1], 0), (H[2], 3), (H[1], 7)],
    "doc-c": [(H[2], 1), (H[4], 2)],
    "doc-b": [(H[0], 5), (H[2], 9)],
}


def _arrays():
    """The index arrays for DOCS, computed the slow and obvious way."""
    fingerprints = np.array(sorted({fp for d in DOCS.values() for fp, _ in d}), dtype=np.uint64)
    fp_id = {int(fp): i for i, fp in enumerate(fingerprints)}

    forward_bounds = [0]
    forward_entries = []
    for entries in DOCS.values():
        for fp, pos in sorted(entries, key=lambda e: e[1]):
            forward_entries.append((fp_id[int(fp)], pos))
        forward_bounds.append(len(forward_entries))

    inverse_bounds = [0]
    inverse_docs = []
    for fp in fingerprints:
        inverse_docs.extend(
            d for d, entries in enumerate(DOCS.values()) if any(f == fp for f, _ in entries)
        )
        inverse_bounds.append(len(inverse_docs))

    return dict(
        meta=winnower.Winnower().to_metadata(),
        doc_names=list(DOCS),
        fingerprints=fingerprints,
        forward_bounds=np.array(forward_bounds, dtype=np.uint64),
        forward_entries=np.array(forward_entries, dtype=FORWARD_DTYPE),
        inverse_bounds=np.array(inverse_bounds, dtype=np.uint64),
        inverse_docs=np.array(inverse_docs, dtype=np.uint32),
    )


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("double_index")
    DiskBasedDoubleIndex.save(str(path), **_arrays())
    return str(path)


@pytest.fixture(params=[1, 2], ids=["serial", "threads"])
def index(index_dir, request):
    idx = DiskBasedDoubleIndex(index_dir, n_workers=request.param)
    yield idx
    idx.close()


def test_counts_and_metadata(index):
    assert index.num_documents == 3
    assert index.num_fingerprints == 4  # H[3] is not in any document
    assert index.num_entries == 7
    assert index.get_metadata() == winnower.Winnower().to_metadata()
    assert index.fingerprints.tolist() == [0x1000, 0x2000, 0x3000, 0x5000]


def test_doc_names(index):
    assert [index.doc_name(i) for i in range(3)] == ["doc-a", "doc-c", "doc-b"]
    assert [index.doc_id(n) for n in ("doc-a", "doc-b", "doc-c")] == [0, 2, 1]
    with pytest.raises(KeyError):
        index.doc_id("doc-z")


def test_fingerprint_ids(index):
    ids = index.fingerprint_ids(np.array([H[2], H[3], H[0], 0, 2**64 - 1], dtype=np.uint64))
    assert ids.tolist() == [2, -1, 0, -1, -1]
    assert index.fingerprint_ids(np.empty(0, dtype=np.uint64)).tolist() == []


def test_forward(index):
    a = index.forward(0)
    assert a.dtype == FORWARD_DTYPE
    assert a["fp"].tolist() == [1, 2, 1]
    assert a["position"].tolist() == [0, 3, 7]
    assert index.fingerprints[a["fp"]].tolist() == [H[1], H[2], H[1]]

    batch = index.forward_batch([2, 0, 1])
    assert [b["position"].tolist() for b in batch] == [[5, 9], [0, 3, 7], [1, 2]]
    assert index.forward_batch([]) == []


def test_inverse(index):
    assert index.inverse(2).tolist() == [0, 1, 2]  # H[2] is in every doc
    assert index.inverse(1).tolist() == [0]  # H[1] twice in doc 0, listed once
    assert [b.tolist() for b in index.inverse_batch([3, 0])] == [[1], [2]]


def test_forward_and_inverse_agree(index):
    for d in range(index.num_documents):
        for fp in np.unique(index.forward(d)["fp"]):
            assert d in index.inverse(int(fp)).tolist()
    for f in range(index.num_fingerprints):
        for d in index.inverse(f):
            assert f in index.forward(int(d))["fp"].tolist()


@pytest.mark.parametrize(
    "field, bad",
    [
        ("fingerprints", np.array([3, 2, 1, 0], dtype=np.uint64)),
        ("forward_bounds", np.array([0, 3, 5], dtype=np.uint64)),  # wrong length
        ("inverse_bounds", np.array([0, 2, 1, 4, 6], dtype=np.uint64)),  # decreasing
        ("inverse_docs", np.array([0, 1, 2, 3, 4], dtype=np.uint32)),  # doc 3, 4 do not exist
    ],
)
def test_save_rejects_inconsistent_arrays(tmp_path, field, bad):
    arrays = _arrays()
    arrays[field] = bad
    with pytest.raises(ValueError):
        DiskBasedDoubleIndex.save(str(tmp_path), **arrays)
