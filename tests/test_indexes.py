"""Round-trip tests for deja_lu.indexes: a toy partial index, and a synthetic final
index large enough to span several lookup and head blocks."""

import json
import os
import shutil

import numpy as np
import pytest

from deja_lu import indexes, winnower
from deja_lu.indexes import (
    DOC_ID_DTYPE,
    DOC_INFOS_FILE,
    FINGERPRINT_BLOCK,
    FINGERPRINT_BLOCKS_FILE,
    FINGERPRINTS_FILE,
    FORWARD_DTYPE,
    HEAD_BLOCK,
    LOCATION_DTYPE,
    MAX_DOC_NAME_BYTES,
    MAX_FP_ID,
    MAX_POSITION,
    META_FILE,
    NO_FILE,
    ForwardIndex,
    doc_name_hashes,
    doc_name_order,
    encode_doc_names,
    entry_fp_ids,
    pack_entries,
    replace_fp_ids,
    unpack_entries,
)


def in_id_order(names):
    """The names as they must be passed to ``ForwardIndex.save``: in doc id order."""
    encoded = encode_doc_names(names)
    return [name.decode("utf-8") for name in encoded[doc_name_order(encoded)]]


# Toy corpus: fingerprint hashes are arbitrary uint64 values; H[2] is shared by all
# documents, H[1] occurs twice in doc 0, H[3] occurs in no document.  The documents
# are listed by doc id; which name goes with which id follows the name hashes.
H = np.array([0x1000, 0x2000, 0x3000, 0x4000, 0x5000], dtype=np.uint64)
NAMES = in_id_order(["doc-a", "doc-b", "doc-c"])
DOCS = dict(
    zip(
        NAMES,
        [
            [(H[1], 0), (H[2], 3), (H[1], 7)],
            [(H[2], 1), (H[4], 2)],
            [(H[0], 5), (H[2], 9)],
        ],
    )
)
K = 2  # smaller than the df of H[2], so that its head is truncated


def _flat_heads(postings, k):
    return np.array([d for docs in postings for d in docs[:k]], dtype=DOC_ID_DTYPE)


def _arrays(k=K):
    """The (partial) index arrays for DOCS, computed the slow and obvious way."""
    fingerprints = np.array(sorted({fp for d in DOCS.values() for fp, _ in d}), dtype=np.uint64)
    fp_id = {int(fp): i for i, fp in enumerate(fingerprints)}

    forward_bounds = [0]
    forward_entries = []
    for entries in DOCS.values():
        for fp, pos in sorted(entries, key=lambda e: e[1]):
            forward_entries.append((fp_id[int(fp)], pos))
        forward_bounds.append(len(forward_entries))
    postings = [
        [d for d, entries in enumerate(DOCS.values()) if any(f == fp for f, _ in entries)] for fp in fingerprints
    ]
    return dict(
        meta=winnower.Winnower().to_metadata(),
        doc_names=list(DOCS),
        fingerprints=fingerprints,
        forward_bounds=np.array(forward_bounds, dtype=np.uint64),
        forward_entries=np.array(forward_entries, dtype=FORWARD_DTYPE),
        df=np.array([len(p) for p in postings], dtype=np.uint32),
        heads=_flat_heads(postings, k),
        k=k,
    )


# Synthetic final index: more fingerprints than a lookup / head block, every
# fingerprint in at least two documents.
N_FINAL, N_FINAL_DOCS, K_FINAL = 3 * FINGERPRINT_BLOCK + 37, 40, 3
assert FINGERPRINT_BLOCK == HEAD_BLOCK


def _final_arrays(seed=0):
    """``(arrays for ForwardIndex.save, postings)`` of a random final index."""
    rng = np.random.default_rng(seed)
    hashes = np.unique(rng.integers(0, 2**63, size=3 * N_FINAL, dtype=np.uint64))[:N_FINAL]
    df = rng.integers(2, 9, size=N_FINAL)  # 2 .. 8
    postings = [np.sort(rng.choice(N_FINAL_DOCS, size=int(n), replace=False)).tolist() for n in df]
    per_doc = [[] for _ in range(N_FINAL_DOCS)]
    for f, docs in enumerate(postings):
        for d in docs:
            per_doc[d].append(f)
    bounds, entries = [0], []
    for fps in per_doc:
        fps = [fps[i] for i in rng.permutation(len(fps))]
        entries.extend((f, 2 * p) for p, f in enumerate(fps))
        bounds.append(len(entries))
    arrays = dict(
        meta=winnower.Winnower().to_metadata(),
        doc_names=in_id_order([f"d{d:03d}" for d in range(N_FINAL_DOCS)]),
        fingerprints=hashes,
        forward_bounds=np.array(bounds, dtype=np.uint64),
        forward_entries=np.array(entries, dtype=FORWARD_DTYPE),
        df=df.astype(np.uint32),
        heads=_flat_heads(postings, K_FINAL),
        k=K_FINAL,
        min_df=2,
    )
    return arrays, postings


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("partial_index")
    ForwardIndex.save(str(path), **_arrays())
    return str(path)


@pytest.fixture(params=[{}, {"df_in_memory": True}, {"names_in_memory": True}], ids=["mmap", "df_in_memory", "names_in_memory"])
def index(index_dir, request):
    idx = ForwardIndex(index_dir, **request.param)
    yield idx
    idx.close()


@pytest.fixture(scope="module")
def final_data():
    return _final_arrays()


@pytest.fixture(scope="module")
def final_dir(tmp_path_factory, final_data):
    path = tmp_path_factory.mktemp("final_index")
    ForwardIndex.save(str(path), **final_data[0])
    return str(path)


@pytest.fixture
def final(final_dir):
    idx = ForwardIndex(final_dir)
    yield idx
    idx.close()


# ----------------------------------------------------------------- partial index


def test_counts_and_metadata(index):
    assert index.min_df == 1
    assert index.K == K
    assert index.num_documents == 3
    assert index.num_fingerprints == 4  # H[3] is not in any document
    assert index.num_entries == 7
    assert index.get_metadata() == winnower.Winnower().to_metadata()
    assert index.fingerprints.tolist() == [0x1000, 0x2000, 0x3000, 0x5000]


def test_doc_names(index):
    assert [index.doc_name(i) for i in range(3)] == NAMES
    assert sorted(NAMES) == ["doc-a", "doc-b", "doc-c"]
    assert [index.doc_id(n) for n in NAMES] == [0, 1, 2]
    assert index.doc_names(np.array([2, 0, 2])) == [NAMES[2], NAMES[0], NAMES[2]]
    for absent in ("doc-z", "", "doc-a\x00", "x" * (MAX_DOC_NAME_BYTES + 1)):
        with pytest.raises(KeyError):
            index.doc_id(absent)
    infos = np.load(os.path.join(index.index_dir, DOC_INFOS_FILE))
    assert infos.dtype["name"] == np.dtype("S5") and infos["name"].tolist() == [n.encode() for n in NAMES]
    # Saved without locations: the documents' corpus locations are unknown.
    assert infos["file"].tolist() == [NO_FILE] * 3
    assert index.corpus_files == []
    assert [index.doc_location(i) for i in range(3)] == [None] * 3
    assert index.doc_locations([2, 0])["file"].tolist() == [NO_FILE] * 2
    with pytest.raises(ValueError, match="did not record"):
        index.retrieve_doc(NAMES[0])
    with pytest.raises(KeyError):
        index.retrieve_doc("doc-z")


def test_doc_locations(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    lines = [json.dumps({"id": name, "text": f"text of {name}"}).encode() for name in NAMES]
    corpus.write_bytes(b"\n".join(lines) + b"\n")
    offsets = np.cumsum([0] + [len(l) + 1 for l in lines[:-1]])
    locations = np.array(list(zip([0, 0, NO_FILE], offsets, [len(l) for l in lines])), dtype=LOCATION_DTYPE)
    ForwardIndex.save(str(tmp_path / "index"), **_arrays(), doc_locations=locations, corpus_files=[str(corpus)])
    with ForwardIndex(str(tmp_path / "index")) as index:
        assert index.corpus_files == [str(corpus)]
        assert index.doc_location(1) == (str(corpus), int(offsets[1]), len(lines[1]))
        assert index.doc_location(2) is None
        assert index.doc_locations([1, 0]).tolist() == locations[[1, 0]].tolist()
        assert index.retrieve_doc(NAMES[1]) == {"id": NAMES[1], "text": f"text of {NAMES[1]}"}
        assert index.retrieve_docs(NAMES[1::-1]) == [{"id": n, "text": f"text of {n}"} for n in NAMES[1::-1]]
        assert index.retrieve_docs_by_id([index.doc_id(n) for n in NAMES[1::-1]]) == index.retrieve_docs(NAMES[1::-1])
        assert index.retrieve_docs([]) == []
        with pytest.raises(ValueError, match="did not record"):
            index.retrieve_docs(NAMES)
    with pytest.raises(ValueError, match="beyond"):
        ForwardIndex.save(str(tmp_path / "bad"), **_arrays(), doc_locations=locations, corpus_files=[])
    with pytest.raises(ValueError, match="one record per document"):
        ForwardIndex.save(str(tmp_path / "bad"), **_arrays(), doc_locations=locations[:2], corpus_files=[str(corpus)])


def test_retrieve_docs_with_all_fields(tmp_path):
    """The fields dropped by utils.normalise_json are kept on request."""
    docs = [{"id": name, "text": f"text of {name}", "u": "http://example.org", "doc_scores": [1], "web-register": {"NA": 0.5}} for name in NAMES]
    lines = [json.dumps(doc).encode() for doc in docs]
    (tmp_path / "corpus.jsonl").write_bytes(b"".join(line + b"\n" for line in lines))
    locations = np.empty(len(NAMES), dtype=LOCATION_DTYPE)
    locations["file"], locations["length"] = 0, [len(line) for line in lines]
    locations["offset"] = np.cumsum([0] + [len(line) + 1 for line in lines[:-1]])
    ForwardIndex.save(str(tmp_path / "index"), **_arrays(), doc_locations=locations, corpus_files=[str(tmp_path / "corpus.jsonl")])
    with ForwardIndex(str(tmp_path / "index")) as index:
        ids = range(len(NAMES))
        assert index.retrieve_docs_by_id(ids, all_fields=True) == docs
        assert index.retrieve_docs_by_id(ids) == [{k: doc[k] for k in ("id", "text", "u")} for doc in docs]


def test_text_lengths(tmp_path, monkeypatch):
    """Lengths in characters (not bytes, nor those of the JSON lines), for every
    document or for some in any order, whatever the chunks they are read in."""
    texts = dict(zip(NAMES, ["kort", "blåbærsyltetøy \"på\" brød", ""]))
    corpora = [tmp_path / "a.jsonl", tmp_path / "b.jsonl"]
    files = [1, 0, 1]  # the order of the corpus is not that of the ids
    locations = np.empty(len(NAMES), dtype=LOCATION_DTYPE)
    contents = [b"", b""]
    for d, name in reversed(list(enumerate(NAMES))):
        line = json.dumps({"id": name, "text": texts[name], "url": "http://example.org"}).encode()
        locations[d] = (files[d], len(contents[files[d]]), len(line))
        contents[files[d]] += line + b"\n"
    for path, content in zip(corpora, contents):
        path.write_bytes(content)
    expected = [len(texts[name]) for name in NAMES]
    ForwardIndex.save(str(tmp_path / "index"), **_arrays(), doc_locations=locations, corpus_files=[str(c) for c in corpora])
    with ForwardIndex(str(tmp_path / "index")) as index:
        for chunk in (1, 2, 4096):
            monkeypatch.setattr(indexes, "TEXT_CHUNK", chunk)
            assert index.text_lengths().tolist() == expected
            assert index.text_lengths([2, 0, 1, 2]).tolist() == [expected[d] for d in (2, 0, 1, 2)]
        assert index.text_lengths([]).tolist() == []
    locations["file"][1] = NO_FILE
    ForwardIndex.save(str(tmp_path / "partial"), **_arrays(), doc_locations=locations, corpus_files=[str(c) for c in corpora])
    with ForwardIndex(str(tmp_path / "partial")) as index:
        assert index.text_lengths([2, 0]).tolist() == [expected[2], expected[0]]
        with pytest.raises(ValueError, match="did not record"):
            index.text_lengths()


def test_save_rejects_names_out_of_id_order(tmp_path):
    arrays = _arrays()
    arrays["doc_names"] = NAMES[::-1]
    with pytest.raises(ValueError, match="doc id order"):
        ForwardIndex.save(str(tmp_path), **arrays)


def test_doc_name_order_follows_the_hashes():
    names = [f"doc-{i}" for i in range(50)] + ["", "dokument-ø", "x" * MAX_DOC_NAME_BYTES]
    encoded = encode_doc_names(names)
    assert encoded.dtype == np.dtype(f"S{MAX_DOC_NAME_BYTES}")
    order = doc_name_order(encoded)
    assert sorted(order.tolist()) == list(range(len(names)))
    hashes = doc_name_hashes(encoded)
    assert len(set(hashes.tolist())) == len(names)
    assert hashes[order].tolist() == sorted(hashes.tolist())
    assert [encoded[i].decode() for i in order] != names  # not the given order
    # The order depends on the names only: not on their order, nor on the width.
    shuffled = np.random.default_rng(0).permutation(len(names))
    again = encode_doc_names([names[i] for i in shuffled])
    assert [again[i].decode() for i in doc_name_order(again)] == [encoded[i].decode() for i in order]
    narrow = encode_doc_names(names[:50])
    assert narrow.dtype == np.dtype("S6")
    assert doc_name_hashes(narrow).tolist() == hashes[:50].tolist()
    assert doc_name_hashes(narrow.astype("S40")).tolist() == hashes[:50].tolist()
    assert doc_name_order(encode_doc_names([])).tolist() == []


def test_doc_name_order_breaks_ties_by_name(monkeypatch):
    from deja_lu import indexes

    monkeypatch.setattr(indexes, "doc_name_hashes", lambda names: np.zeros(len(names), dtype=np.uint64))
    names = ["c", "a", "b", "a", "d"]
    encoded = encode_doc_names(names)
    assert [encoded[i].decode() for i in indexes.doc_name_order(encoded)] == ["a", "a", "b", "c", "d"]
    indexes.check_doc_name_order(encode_doc_names(["a", "a", "b"]))
    with pytest.raises(ValueError):
        indexes.check_doc_name_order(encode_doc_names(["b", "a"]))


def test_encode_doc_names_rejects_unstorable_names():
    with pytest.raises(ValueError, match="exceeds"):
        encode_doc_names(["ok", "x" * (MAX_DOC_NAME_BYTES + 1)])
    with pytest.raises(ValueError, match="NUL"):
        encode_doc_names(["ok", "bad\x00"])
    with pytest.raises(ValueError):
        encode_doc_names(np.array([b"x"], dtype=f"S{MAX_DOC_NAME_BYTES + 1}"))
    assert encode_doc_names([123, "x"]).tolist() == [b"123", b"x"]  # non-string ids are stringified


def test_fingerprint_ids(index):
    ids = index.fingerprint_ids(np.array([H[2], H[3], H[0], 0, 2**64 - 1], dtype=np.uint64))
    assert ids.tolist() == [2, -1, 0, -1, -1]
    assert index.fingerprint_ids(np.empty(0, dtype=np.uint64)).tolist() == []


def test_forward(index):
    a = index.forward(0)
    assert a.dtype == FORWARD_DTYPE
    assert a["fp"].dtype == np.uint64
    assert a["fp"].tolist() == [1, 2, 1]
    assert a["position"].tolist() == [0, 3, 7]
    assert index.fingerprints[a["fp"]].tolist() == [H[1], H[2], H[1]]

    batch = index.forward_batch([2, 0, 1])
    assert [b["position"].tolist() for b in batch] == [[5, 9], [0, 3, 7], [1, 2]]
    assert index.forward_batch([]) == []


def test_df_and_heads(index):
    assert index.num_shared_fingerprints == 1  # only H[2] is in several documents
    assert index.df.tolist() == [1, 1, 3, 1]
    assert index.heads(2).tolist() == [0, 1]  # truncated to K of the 3 documents
    for singleton, doc in ((0, 2), (1, 0), (3, 1)):
        assert index.heads(singleton).tolist() == [doc]
    batch = index.heads_batch([3, 2, 0])
    assert [h.tolist() for h in batch] == [[1], [0, 1], [2]]
    assert index.heads_batch([]) == []
    assert index.head_range(1, 3).tolist() == [0, 0, 1]
    offsets, lengths = index.head_offsets([0, 2, 4])
    assert offsets.tolist() == [0, 2, 5] and lengths.tolist() == [1, 2, 0]


def test_longer_heads(tmp_path):
    ForwardIndex.save(str(tmp_path), **_arrays(k=5))
    idx = ForwardIndex(str(tmp_path))
    assert idx.K == 5
    assert idx.heads(2).tolist() == [0, 1, 2]
    idx.close()


def test_older_format_is_rejected(tmp_path):
    ForwardIndex.save(str(tmp_path), **_arrays())
    for stale in ({}, {"heads": K}, {"heads": K, "final": False}):  # no head length, no min_df
        with open(tmp_path / META_FILE, "w", encoding="utf-8") as f:
            json.dump({**winnower.Winnower().to_metadata(), **stale}, f)
        with pytest.raises(ValueError, match="older format"):
            ForwardIndex(str(tmp_path))


# ------------------------------------------------------------------- final index


def test_final_layout(final, final_data):
    arrays, _ = final_data
    assert final.min_df == 2
    assert final.K == K_FINAL
    assert final.num_fingerprints == final.num_shared_fingerprints == N_FINAL
    assert final.num_documents == N_FINAL_DOCS
    assert final.df.tolist() == arrays["df"].tolist()
    assert final.fingerprints.tolist() == arrays["fingerprints"].tolist()


def test_final_lookup(final, final_data):
    fps = np.asarray(final_data[0]["fingerprints"])
    assert final.fingerprint_ids(fps).tolist() == list(range(N_FINAL))
    rng = np.random.default_rng(1)
    idx = rng.integers(0, N_FINAL, size=400)
    assert final.fingerprint_ids(fps[idx]).tolist() == idx.tolist()
    extremes = np.array([0, 2**64 - 1], dtype=np.uint64)
    absent = np.setdiff1d(np.concatenate([fps + np.uint64(1), fps - np.uint64(1), extremes]), fps)
    assert np.all(final.fingerprint_ids(absent) == -1)


def test_final_heads(final, final_data):
    _, postings = final_data
    for f in range(N_FINAL):
        assert final.heads(f).tolist() == postings[f][:K_FINAL], f
    rng = np.random.default_rng(2)
    ids = np.concatenate([rng.permutation(N_FINAL)[:300], [0, HEAD_BLOCK - 1, HEAD_BLOCK, HEAD_BLOCK + 1, N_FINAL - 1, 7, 7]])
    batch = final.heads_batch(ids)
    assert [h.tolist() for h in batch] == [postings[f][:K_FINAL] for f in ids]
    for head_length in (None, 2):
        entries, owner = final.heads_flat(ids, head_length)
        assert sorted(zip(owner.tolist(), entries.tolist())) == [
            (k, d) for k, f in enumerate(ids) for d in postings[f][:K_FINAL][:head_length]
        ]
    assert [a.tolist() for a in final.heads_flat([])] == [[], []]
    lo, hi = HEAD_BLOCK - 10, 2 * HEAD_BLOCK + 10
    assert final.head_range(lo, hi).tolist() == [d for f in range(lo, hi) for d in postings[f][:K_FINAL]]
    offsets, lengths = final.head_offsets([0, N_FINAL])
    assert offsets.tolist() == [0, sum(min(len(p), K_FINAL) for p in postings)]
    assert lengths.tolist() == [min(len(postings[0]), K_FINAL), 0]


def test_final_forward(final, final_data):
    arrays, postings = final_data
    bounds = arrays["forward_bounds"].tolist()
    for d in (0, 17, N_FINAL_DOCS - 1):
        entries = final.forward(d)
        assert entries.tolist() == arrays["forward_entries"][bounds[d] : bounds[d + 1]].tolist()
        assert all(d in postings[f] for f in entries["fp"].tolist())


# ------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "field, bad",
    [
        ("fingerprints", np.array([0x5000, 0x3000, 0x2000, 0x1000], dtype=np.uint64)),  # not sorted (partial)
        ("forward_bounds", np.array([0, 3, 5], dtype=np.uint64)),  # wrong length
        ("forward_entries", np.array([(7, 0)] * 7, dtype=FORWARD_DTYPE)),  # fingerprint 7 does not exist
        ("df", np.array([1, 1, 3], dtype=np.uint32)),  # wrong df length
        ("df", np.array([1, 1, 0, 1], dtype=np.uint32)),  # df 0
        ("df", np.array([1, 1, 4, 1], dtype=np.uint32)),  # df beyond the number of documents
        ("heads", np.array([2, 0, 0, 1], dtype=DOC_ID_DTYPE)),  # one head entry short
        ("heads", np.array([2, 0, 1, 0, 1], dtype=DOC_ID_DTYPE)),  # head of H[2] not increasing
        ("heads", np.array([3, 0, 0, 1, 1], dtype=DOC_ID_DTYPE)),  # doc 3 does not exist
        ("forward_entries", np.array([(1, MAX_POSITION + 1)] * 7, dtype=FORWARD_DTYPE)),  # position beyond 24 bits
        ("k", 0),
    ],
)
def test_save_rejects_inconsistent_arrays(tmp_path, field, bad):
    arrays = _arrays()
    arrays[field] = bad
    with pytest.raises(ValueError):
        ForwardIndex.save(str(tmp_path), **arrays)


def test_save_final_checks_df(tmp_path, final_data):
    arrays = dict(final_data[0])
    arrays["df"] = arrays["df"].copy()
    arrays["df"][0] = 1  # a singleton in a final index
    with pytest.raises(ValueError):
        ForwardIndex.save(str(tmp_path / "b"), **arrays)
    arrays = dict(final_data[0])
    arrays["fingerprints"] = arrays["fingerprints"].copy()
    arrays["fingerprints"][1] = arrays["fingerprints"][0]  # duplicate hash
    with pytest.raises(ValueError, match="unique"):
        ForwardIndex.save(str(tmp_path / "c"), **arrays)
    assert not os.path.exists(tmp_path / "c" / META_FILE)


# ------------------------------------------------------- without the hash table


def test_final_index_without_fingerprint_hashes(tmp_path, final_data, final):
    arrays, postings = final_data
    path = tmp_path / "no_hashes"
    ForwardIndex.save(str(path), **arrays, fingerprint_hashes=False)
    assert not os.path.exists(path / FINGERPRINTS_FILE) and not os.path.exists(path / FINGERPRINT_BLOCKS_FILE)
    with ForwardIndex(str(path)) as index:
        assert final.has_fingerprint_hashes and not index.has_fingerprint_hashes
        assert index.fingerprints is None
        assert index.min_df == 2 and index.num_fingerprints == N_FINAL
        # Everything addressed by id still works.
        assert index.df.tolist() == arrays["df"].tolist()
        assert index.heads(3).tolist() == postings[3][:K_FINAL]
        assert index.forward(17).tolist() == final.forward(17).tolist()
        with pytest.raises(ValueError, match="fingerprint_hashes=False"):
            index.fingerprint_ids(arrays["fingerprints"][:5])


def test_only_an_index_without_singletons_may_omit_the_hashes(tmp_path, index_dir):
    with pytest.raises(ValueError, match="min_df = 1"):
        ForwardIndex.save(str(tmp_path / "partial"), **_arrays(), fingerprint_hashes=False)
    with pytest.raises(ValueError, match="min_df"):
        ForwardIndex.save(str(tmp_path / "zero"), **_arrays(), min_df=0)
    # An index keeping every fingerprint but missing the file is broken, not hash-less.
    shutil.copytree(index_dir, tmp_path / "broken")
    os.remove(tmp_path / "broken" / FINGERPRINTS_FILE)
    with pytest.raises(ValueError, match=FINGERPRINTS_FILE):
        ForwardIndex(str(tmp_path / "broken"))


# --------------------------------------------------------------- packed entries


def test_pack_and_unpack_entries():
    fp = np.array([0, 1, MAX_FP_ID, 12345], dtype=np.uint64)
    pos = np.array([0, MAX_POSITION, 7, 42], dtype=np.uint32)
    packed = pack_entries(fp, pos)
    assert packed.dtype == np.uint64
    assert entry_fp_ids(packed).tolist() == fp.tolist()
    entries = unpack_entries(packed)
    assert entries.dtype == FORWARD_DTYPE
    assert entries["fp"].tolist() == fp.tolist() and entries["position"].tolist() == pos.tolist()
    replaced = replace_fp_ids(packed, fp[::-1])
    assert entry_fp_ids(replaced).tolist() == fp[::-1].tolist()
    assert unpack_entries(replaced)["position"].tolist() == pos.tolist()
    assert len(pack_entries(fp[:0], pos[:0])) == 0 and len(unpack_entries(packed[:0])) == 0
    with pytest.raises(ValueError):
        pack_entries(np.array([MAX_FP_ID + 1], dtype=np.uint64), np.array([0], dtype=np.uint32))
    with pytest.raises(ValueError):
        pack_entries(np.array([1], dtype=np.uint64), np.array([MAX_POSITION + 1], dtype=np.uint32))


def test_doc_ids_are_64_bit(index):
    assert index.heads(2).dtype == DOC_ID_DTYPE == np.uint64
    assert index.heads_batch([2])[0].dtype == np.uint64
