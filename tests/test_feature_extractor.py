"""Tests of deja_lu.feature_extractor: the features of a document, the web graph
reduction and lookups on a tiny fake Common Crawl release, and the extraction for the
clustered documents of a run over a small HPLT-like corpus of two compressed files
(the texts of ``test_retrieval``, with known reuse relations), incl. several jobs and
resuming, the language and the missing fields of the corpus, and the URLs of the members
of the clusters.
"""

import gzip
import json
import os
import shutil
import sys

import numpy as np
import pytest
import zstandard
from test_clustering import PARAMS, K
from test_retrieval import LENGTH, SMALL_DOCS, UNRELATED, WINDOW

from deja_lu import clusters, index_builder, indexes, seekable
from deja_lu import feature_extractor as fe
from deja_lu.clustering import DOC_FEATS_DIR, read_run, run_clustering
from deja_lu.clusters import ClusteringResults
from deja_lu.feature_extractor import DocFeatures, FeatureExtractor, WebGraph, hostname, registered_domain, reverse_host, url_date
from deja_lu.indexes import ForwardIndex

NOB = "Dette er en lang tekst på norsk bokmål som handler om forskning og utvikling. " * 6
ENG = "This is a long text in English about research and development in Norway. " * 6

# (id, host, path, extra fields)
DOCS = [
    ("doc-a1", "www.yr.no", "/2015/06/18/varsel", {"cluster_size": 8, "doc_scores": [8.9, 10, 10]}),
    ("doc-a2", "blog.example.com", "/post?id=3", {"cluster_size": 1, "doc_scores": [5.0, 7, 7]}),
    ("doc-a3", "news.vg.no", "/artikkel/123", {"cluster_size": 2}),
    ("doc-b1", "www.yr.no", "/annet", {}),
    ("doc-b2", "unknown.host.xyz", "/x", {}),
    ("doc-c1", "www.bbc.co.uk", "/news/1", {}),
    ("doc-c2", "blog.example.com", "/english", {}),
    ("doc-other", "other.example.org", "/nothing", {}),
]
CORPUS_HOSTS = {h for _, h, _, _ in DOCS}
# the fake CC release: vertices (the corpus hosts but unknown.host.xyz, plus two others) and arcs
CC_HOSTS = ["blog.example.com", "news.vg.no", "other.example.org", "www.bbc.co.uk", "www.yr.no", "zzz.unrelated.net", "aaa.first.com"]
ARCS = [("blog.example.com", "www.yr.no"), ("news.vg.no", "www.yr.no"), ("www.yr.no", "news.vg.no"),
        ("other.example.org", "www.bbc.co.uk"), ("other.example.org", "zzz.unrelated.net")]


def make_doc(doc_id, host, path, extra, text):
    doc = {
        "text": "Innledning.\n" + text,
        "xml": "<doc><main><p>" + text + "</p></main></doc>",
        "f": "./WIDE-20150618095518-crawl805/WIDE-20150618101201-05801.warc.gz",
        "o": 427396708,
        "u": f"http://{host}{path}",
        "c": "text/html",
        "ts": "2015-06-18T10:43:29Z",
        "id": doc_id,
        "openlid_v3": {"lang": ["nob_Latn", "nno_Latn", "dan_Latn"], "prob": [0.98, 0.015, 0.001]},
        "seg_langs_openlid_v3": ["nob_Latn", "nob_Latn", "eng_Latn"],
        "allowed": True,
        "htmllang": ["nb-no"],
        "crawl_id": "wide00012",
        "filter": "keep",
        "pii": [[3, 8]],
        "web-register": {"NA": 0.6, "MT": 0.03, "IN": 0.2},
        "bsc-edu": 0.9,
        "finepdfs-edu": 1.1,
        "jql": {"gemma-sf-b": 2.0, "llama-sf-b": 1.0},
        "propella-4b": {"content_quality": "good", "one_sentence_description": "drop me"},
    }
    doc.update(extra)
    return doc


def write_zst(path, docs):
    with open(path, "wb") as f, zstandard.ZstdCompressor().stream_writer(f) as w:
        for doc in docs:
            w.write(json.dumps(doc, ensure_ascii=False).encode("utf-8") + b"\n")
    return str(path)


class FakeLID:
    """fastText-like: Norwegian if the text looks like NOB, else English."""

    def predict(self, text, k=1):
        lang = "nob_Latn" if "norsk" in text else "eng_Latn"
        return [f"__label__{lang}", "__label__dan_Latn"][:k], np.array([0.95, 0.04][:k])


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    docs = [make_doc(*spec, text=NOB) for spec in DOCS]
    return [write_zst(root / "1_1.jsonl.zst", docs[:4]), write_zst(root / "1_2.jsonl.zst", docs[4:])]


@pytest.fixture(scope="module")
def cc_dir(tmp_path_factory):
    """A fake CC release: two vertices files, two edges files, host and domain ranks."""
    root = tmp_path_factory.mktemp("cc")
    for sub in ("host/vertices", "host/edges", "domain"):
        os.makedirs(root / sub)
    revs = sorted(reverse_host(h) for h in CC_HOSTS)
    vid = {rev: i for i, rev in enumerate(revs)}
    for nr, part in enumerate((revs[:4], revs[4:])):
        with gzip.open(root / "host/vertices" / f"part-0000{nr}.txt.gz", "wt") as f:
            f.writelines(f"{vid[rev]}\t{rev}\n" for rev in part)
    arcs = [(vid[reverse_host(a)], vid[reverse_host(b)]) for a, b in ARCS]
    for nr, part in enumerate((arcs[:3], arcs[3:])):
        with gzip.open(root / "host/edges" / f"part-0000{nr}.txt.gz", "wt") as f:
            f.writelines(f"{a}\t{b}\n" for a, b in part)
    with gzip.open(root / "host" / "cc-test-host-ranks.txt.gz", "wt") as f:
        f.write("#harmonicc_pos\t#harmonicc_val\t#pr_pos\t#pr_val\t#host_rev\n")
        f.writelines(f"{pos}\t{1000.0 / pos}\t{pos + 1}\t{0.1 / pos}\t{rev}\n" for pos, rev in enumerate(revs, start=1))
    with gzip.open(root / "domain" / "cc-test-domain-ranks.txt.gz", "wt") as f:
        f.write("#harmonicc_pos\t#harmonicc_val\t#pr_pos\t#pr_val\t#host_rev\t#n_hosts\n")
        f.write("1\t900.0\t1\t0.2\tno.yr\t12\n2\t800.0\t3\t0.1\tcom.example\t3\n3\t700.0\t2\t0.1\txyz.host\t1\n")
    return str(root)


@pytest.fixture(scope="module")
def graph(cc_dir, tmp_path_factory):
    return WebGraph.build(cc_dir, CORPUS_HOSTS, str(tmp_path_factory.mktemp("wg") / "webgraph.npz"), n_workers=2)


@pytest.fixture
def extractor(graph):
    return FeatureExtractor("nob_Latn", lid=FakeLID(), webgraph=graph, passage_chars=100)


# -- helpers


def test_host_helpers():
    assert hostname("http://www.yr.no/stad/Noreg/") == "www.yr.no"
    assert hostname("https://Example.COM.:8080/x") == "example.com"
    assert hostname(None) is None and hostname("not a url") is None and hostname("http://[broken/x") is None
    assert reverse_host("www.yr.no") == "no.yr.www"
    assert registered_domain("www.bbc.co.uk") == "bbc.co.uk" and registered_domain("news.vg.no") == "vg.no"
    assert registered_domain("81.0.12.3") == "81.0.12.3"
    assert url_date("http://x.no/2015/06/18/varsel") == "2015-06-18"
    assert url_date("http://x.no/blog/2021-03/post") == "2021-03"
    assert url_date("http://x.no/item/123456") is None and url_date("http://[broken/2021-03/x") is None


def test_collect_corpus_hosts(corpus):
    assert fe.collect_corpus_hosts(corpus, n_workers=2) == CORPUS_HOSTS


# -- language and text features


def test_verify_lang(extractor):
    assert extractor.verify_lang(NOB) and not extractor.verify_lang(ENG) and extractor.verify_lang(ENG, "eng_Latn")
    assert extractor.predict_lang(NOB) == ("nob_Latn", pytest.approx(0.95)) and extractor.predict_lang("  ") == (None, 0.0)


def test_extract_text_feats(extractor):
    doc = make_doc(*DOCS[0], text=NOB)
    feats = extractor.extract_text_feats(doc)
    assert feats["url"] == doc["u"] and feats["host"] == "www.yr.no" and feats["domain"] == "yr.no"
    assert feats["tld"] == "no" and feats["url_depth"] == 4
    assert feats["mime_type"] == "text/html" and feats["warc_file"] == doc["f"] and feats["warc_offset"] == 427396708
    assert feats["is_https"] is False and feats["url_has_query"] is False and feats["url_date"] == "2015-06-18"
    assert feats["n_chars"] == len(doc["text"]) and feats["n_segments"] == 2 and feats["n_words"] > 50
    assert feats["wds_score"] == 8.9 and feats["minhash_cluster_size"] == 8
    assert feats["bsc_edu"] == 0.9 and feats["finepdfs_edu"] == 1.1 and feats["jql_mean"] == 1.5
    assert feats["register_top"] == "NA" and feats["register_mt"] == 0.03 and feats["propella"] == {"content_quality": "good"}
    assert feats["lang_top"] == "nob_Latn" and feats["lang_prob"] == 0.98 and feats["seg_lang_ratio"] == pytest.approx(2 / 3)
    assert feats["html_lang"] == "nb-no" and feats["crawl_ts"] == "2015-06-18T10:43:29Z" and feats["crawl_source"] == "IA"
    assert feats["robots_allowed"] is True and feats["n_pii"] == 1
    assert feats["pub_date"] is None or feats["pub_date"] <= "2015-06-18"  # None without htmldate
    assert extractor.extract_text_feats(doc, lang_code="nno_Latn")["lang_prob"] == 0.015
    assert extractor.extract_text_feats(make_doc(*DOCS[1], text=NOB))["url_has_query"] is True
    bare = extractor.extract_text_feats({"id": "x", "text": "a b c"})
    assert bare["host"] is None and bare["wds_score"] is None and bare["n_words"] == 3 and bare["lang_prob"] is None
    assert bare["domain"] is None and bare["warc_file"] is None and list(bare) == list(feats)
    broken = extractor.extract_text_feats({"id": "x", "text": "a b c", "u": "http://[broken/x"})  # not a valid URL
    assert broken["url"] == "http://[broken/x" and broken["host"] is None and broken["url_depth"] is None


def test_corpus_fields_tell_what_each_feature_needs():
    extractor = FeatureExtractor("nob_Latn", pub_date=False)
    doc = make_doc(*DOCS[0], text=NOB)
    feats = extractor.extract_text_feats(doc)
    assert set(fe.CORPUS_FIELDS) <= set(doc) and [k for k, v in feats.items() if v is None] == ["pub_date"]
    assert sorted(feat for spec in fe.CORPUS_FIELDS.values() for feat in spec.feats) == sorted(feats)  # each listed once
    # Without a field, or with a value of another type, its features are None and the others are not affected.
    for field, spec in fe.CORPUS_FIELDS.items():
        if field == "text":  # always there
            continue
        without = {k: v for k, v in doc.items() if k != field}
        for other in (without, {**doc, field: None}, {**doc, field: 12 if str in spec.types else "wrong"}):
            expected = {k: None if k in spec.feats else v for k, v in feats.items()}
            assert extractor.extract_text_feats(other) == expected, field


def test_corpus_fields_have_other_names():
    doc = {"id": "x", "text": NOB, "url": "http://www.yr.no/x", "openlid_v2": {"lang": ["nob_Latn"], "prob": [0.7]}, "seg_langs": ["nob_Latn"]}
    extractor = FeatureExtractor("nob_Latn", pub_date=False)
    for other in (doc, {**doc, "u": "", "openlid_v3": {}, "seg_langs_openlid_v3": []}):  # an empty value is passed over
        feats = extractor.extract_text_feats(other)
        assert feats["host"] == "www.yr.no" and feats["lang_prob"] == 0.7 and feats["seg_lang_ratio"] == 1.0
    assert fe.doc_url(doc) == "http://www.yr.no/x" and fe.doc_url({"u": ""}) is None


def test_features_without_a_language():
    extractor = FeatureExtractor(lid=FakeLID(), pub_date=False)
    feats = extractor.extract_text_feats(make_doc(*DOCS[0], text=NOB))
    assert feats["lang_top"] == "nob_Latn" and feats["lang_prob"] is None and feats["seg_lang_ratio"] is None
    assert extractor.verify_lang(NOB, "nob_Latn")
    with pytest.raises(ValueError, match="lang_code"):
        extractor.verify_lang(NOB)


def test_most_common_lang():
    def in_lang(*langs, field="openlid_v3"):
        return {"text": "x", field: {"lang": list(langs), "prob": [1 / len(langs)] * len(langs)}}

    docs = [in_lang("nob_Latn", "nno_Latn"), in_lang("nno_Latn", "nob_Latn"), in_lang("nno_Latn", field="openlid_v2"), {"text": "x"}]
    assert fe.most_common_lang(docs) == ("nno_Latn", 2)
    assert fe.most_common_lang([{"text": "x"}, {"text": "x", "openlid_v3": {}}]) == fe.most_common_lang([]) == (None, 0)


def test_check_corpus_fields(capsys):
    docs = [{"text": "x", "u": "http://a.no", "allowed": False}, {"text": "x", "pii": [], "jql": "wrong"}]
    assert fe.check_corpus_fields(docs) == [f for f in fe.CORPUS_FIELDS if f not in {"text", "u", "allowed", "pii"}]
    err = capsys.readouterr().err
    assert "none of the 2 documents" in err and "   jql: jql_mean\n" in err and "openlid_v3 / openlid_v2: lang_top, lang_prob\n" in err
    assert "robots_allowed" not in err and "n_pii" not in err and "url_depth" not in err
    assert fe.check_corpus_fields([make_doc(*DOCS[0], text=NOB), {"text": "x"}]) == fe.check_corpus_fields([]) == []
    assert capsys.readouterr().err == ""


# -- web graph


def test_webgraph(graph, tmp_path):
    assert len(graph) == len(CORPUS_HOSTS) and graph.meta["n_found"] == 5
    yr = graph.host_feats("www.yr.no")
    assert yr["found"] and yr["hc_pos"] >= 1 and yr["pr_val"] > 0 and yr["in_degree"] == 2 and yr["out_degree"] == 1
    assert yr["domain"] == "yr.no" and yr["domain_hc_pos"] == 1 and yr["domain_n_hosts"] == 12
    assert graph.host_feats("other.example.org")["out_degree"] == 2  # the arc to zzz.unrelated.net counts
    unknown = graph.host_feats("unknown.host.xyz")  # not a CC vertex, but its domain is ranked
    assert not unknown["found"] and unknown["hc_pos"] is None and unknown["in_degree"] is None and unknown["domain_hc_pos"] == 3
    assert graph.host_feats("never.seen.com") is None and graph.host_feats(None) is None

    assert graph.has_link("blog.example.com", "www.yr.no") and not graph.has_link("www.yr.no", "blog.example.com")
    assert graph.has_link("www.yr.no", "news.vg.no") and not graph.has_link("www.yr.no", "nope.com")
    links = graph.links_among(["www.yr.no", "news.vg.no", "blog.example.com", "unknown.host.xyz", None])
    assert sorted(links) == [("blog.example.com", "www.yr.no"), ("news.vg.no", "www.yr.no"), ("www.yr.no", "news.vg.no")]

    graph.save(str(tmp_path / "copy.npz"))
    loaded = WebGraph.load(str(tmp_path / "copy.npz"))
    assert loaded.host_feats("www.yr.no") == yr and loaded.meta == graph.meta and len(loaded.edges) == len(graph.edges)


def test_cc_files_and_download_script(cc_dir, tmp_path):
    files = fe.cc_files(cc_dir)
    assert len(files["vertices"]) == 2 and len(files["edges"]) == 2 and files["domain_ranks"]
    with pytest.raises(FileNotFoundError):
        fe.cc_files(str(tmp_path))
    assert "host-ranks.txt.gz" in fe.cc_download_script("/data/cc") and fe.CC_RELEASE in fe.cc_download_script("/data/cc")


def test_graph_feats_without_graph():
    extractor = FeatureExtractor("nob_Latn", lid=FakeLID())
    assert extractor.extract_graph_feats(["a.com", None]) == ({"a.com": None}, [])


# -- the documents of a clustering run

CLUSTERED = {name for name, _ in SMALL_DOCS} - UNRELATED
NO_DATES = dict(pub_date=False)  # htmldate is optional


def run_doc(nr):
    """The document number ``nr`` of SMALL_DOCS, as in the corpus; "pair-b" has no
    metadata, like the test documents inserted in a corpus."""
    name, tokens = SMALL_DOCS[nr]
    doc = make_doc(name, f"www.site{nr}.no", f"/2015/06/{nr + 1:02d}/x", {"doc_scores": [float(nr)], "cluster_size": nr}, " ".join(tokens))
    return {"id": name, "text": doc["text"]} if name == "pair-b" else doc


def expected_records():
    extractor = FeatureExtractor("nob_Latn", **NO_DATES)
    return {
        name: {"id": name, "corpus_file": "1_1" if nr < 4 else "1_2", **extractor.extract_text_feats(run_doc(nr))}
        for nr, (name, _) in enumerate(SMALL_DOCS) if name in CLUSTERED
    }


@pytest.fixture(scope="module")
def clustered_run(tmp_path_factory):
    """A clustering run over the merged index of two seekable corpus files."""
    root = tmp_path_factory.mktemp("run")
    partial = []
    for unit, numbers in (("1_1", range(4)), ("1_2", range(4, len(SMALL_DOCS)))):
        corpus_file = str(root / f"{unit}.jsonl.zst")
        seekable.write_seekable(corpus_file, [json.dumps(run_doc(nr), ensure_ascii=False).encode("utf-8") + b"\n" for nr in numbers])
        partial.append(str(root / f"partial_{unit}"))
        index_builder.build_index(corpus_file, partial[-1], LENGTH, WINDOW, n_workers=1, nb_heads=K, compact_index=False).close()
    index_builder.merge_indexes(partial, str(root / "index"), n_workers=1, compact_index=True).close()
    run_clustering(str(root / "index"), str(root / "clustering"), PARAMS, n_workers=1)
    return str(root / "clustering")


@pytest.fixture
def run_dir(clustered_run, tmp_path):
    return shutil.copytree(clustered_run, str(tmp_path / "clustering"))


def add_feats(run_dir, **options):
    with ClusteringResults.read_from_dir(run_dir) as results:
        results.add_feats(**{**NO_DATES, **options})


@pytest.fixture
def in_process(monkeypatch):
    """Process the parts in this process, a few documents at a time."""
    monkeypatch.setattr(index_builder, "_run_pool", lambda n_workers, fn, tasks, unit: [fn(task) for task in tasks])
    monkeypatch.setattr(indexes, "TEXT_CHUNK", 2)


def doc_ids_of(run_dir, names):
    with ForwardIndex(read_run(run_dir)[0]) as index:
        return [index.doc_id(name) for name in names]


def parts_done(run_dir):
    return sorted(name for name in os.listdir(os.path.join(run_dir, DOC_FEATS_DIR)) if name.endswith(".npy"))


@pytest.mark.parametrize("n_workers, docs_per_part", [(1, 100), (2, 3)])
def test_add_feats(run_dir, n_workers, docs_per_part):
    add_feats(run_dir, n_workers=n_workers, docs_per_part=docs_per_part)
    feats, expected = DocFeatures(run_dir), expected_records()
    # One record per document in a cluster, none for the others, in the order of the corpus.
    assert [r["id"] for r in feats] == [name for name, _ in SMALL_DOCS if name in CLUSTERED]
    assert {r["id"]: r for r in feats} == json.loads(json.dumps(expected))
    assert len(feats) == len(CLUSTERED) == feats.params["n_docs"] and feats.params["n_parts"] == -(-len(CLUSTERED) // docs_per_part)
    # The fields that utils.normalise_json drops by default are there.
    quote = next(r for r in feats if r["id"] == "quote-a")
    assert quote["url"] == "http://www.site2.no/2015/06/03/x" and quote["domain"] == "site2.no"
    assert quote["wds_score"] == 2.0 and quote["register_top"] == "NA" and quote["seg_lang_ratio"] == pytest.approx(2 / 3)
    bare = next(r for r in feats if r["id"] == "pair-b")
    assert bare["url"] is None and bare["wds_score"] is None and bare["n_words"] > 100

    # By document id, in any order.
    names = ["twin", "pair-b", "quote-c", "twin"]
    assert [r["id"] for r in feats.get(doc_ids_of(run_dir, names))] == names and feats.get([]) == []
    assert feats.doc_ids.tolist() == sorted(doc_ids_of(run_dir, CLUSTERED))
    (clustered, solo) = doc_ids_of(run_dir, ["orig", "solo-1"])
    assert clustered in feats and solo not in feats
    with pytest.raises(KeyError, match="in no cluster"):
        feats.get([clustered, solo])

    # As a table, by document id.
    frame = feats.to_frame(["id", "url"])
    assert list(frame.columns) == ["id", "url"] and frame.index.tolist() == feats.doc_ids.tolist()
    assert frame["id"].tolist() == [r["id"] for r in feats.get(feats.doc_ids)]
    assert frame.loc[clustered, "url"] == "http://www.site0.no/2015/06/01/x"
    assert list(feats.to_frame().columns) == list(expected["orig"])
    with pytest.raises(KeyError):
        feats.to_frame(["no_such_field"])


def test_jobs_and_resume(run_dir, in_process):
    """The jobs share the parts; a rerun fills the gaps, with any number of jobs."""
    with pytest.raises(FileNotFoundError, match="no document features"):
        DocFeatures(run_dir)
    add_feats(run_dir, job=1, n_jobs=2, docs_per_part=2)
    assert len(CLUSTERED) == 7 and parts_done(run_dir) == ["part-00001.npy", "part-00003.npy"]
    with pytest.raises(ValueError, match="2 of the 4 parts"):
        DocFeatures(run_dir)
    for job in range(3):
        add_feats(run_dir, job=job, n_jobs=3, docs_per_part=2)
    complete = {r["id"]: r for r in DocFeatures(run_dir)}
    assert complete == json.loads(json.dumps(expected_records()))

    # Only the part without its lookup array (written last) is made again.
    feats_dir = os.path.join(run_dir, DOC_FEATS_DIR)
    os.remove(os.path.join(feats_dir, "part-00002.npy"))
    for name in os.listdir(feats_dir):
        os.utime(os.path.join(feats_dir, name), (1, 1))
    add_feats(run_dir, docs_per_part=2)
    changed = {name for name in os.listdir(feats_dir) if os.stat(os.path.join(feats_dir, name)).st_mtime != 1}
    assert changed == {"part-00002.npy", "part-00002.jsonl.zst"}
    assert {r["id"]: r for r in DocFeatures(run_dir)} == complete
    assert not [name for name in os.listdir(feats_dir) if ".tmp" in name]
    for bad in (dict(job=2, n_jobs=2), dict(docs_per_part=0), dict(n_jobs=2, delete_existing=True)):
        with pytest.raises(ValueError):
            add_feats(run_dir, **bad)


def test_features_of_other_settings_or_edges_are_refused(run_dir, in_process):
    add_feats(run_dir)
    with pytest.raises(ValueError, match="lang_code"):
        add_feats(run_dir, lang_code="nno_Latn")
    with pytest.raises(ValueError, match="docs_per_part"):
        add_feats(run_dir, docs_per_part=2)
    add_feats(run_dir, lang_code="nno_Latn", delete_existing=True, docs_per_part=2)
    assert DocFeatures(run_dir).params["lang_code"] == "nno_Latn" and len(parts_done(run_dir)) == 4

    # A range of edges is gone: the clustering is not complete, and its features are not those of its edges.
    done_path = os.path.join(run_dir, "done-0000.jsonl")
    with open(done_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    with open(done_path, "w", encoding="utf-8") as f:
        f.writelines(lines[:-1])
    with pytest.raises(ValueError, match="out of date"):
        DocFeatures(run_dir)
    with pytest.raises(ValueError, match="not complete"):
        add_feats(run_dir, lang_code="nno_Latn", docs_per_part=2)


def test_missing_htmldate_is_reported_before_the_run(run_dir, in_process, monkeypatch):
    monkeypatch.setitem(sys.modules, "htmldate", None)  # makes its import fail
    with pytest.raises(ImportError, match="pub_date=False"):
        add_feats(run_dir, pub_date=True)
    assert not os.path.exists(os.path.join(run_dir, DOC_FEATS_DIR))


def test_language_and_missing_fields_of_the_corpus(run_dir, in_process, monkeypatch, capsys):
    add_feats(run_dir)
    out, err = capsys.readouterr()
    assert DocFeatures(run_dir).params["lang_code"] == "nob_Latn" and "nob_Latn (6 of the 7 documents sampled)" in out  # none for pair-b
    assert "the following fields" not in err and "language" not in err

    # The same corpus without some of the fields: reported, and their features are None.
    absent = {"jql", "openlid_v3", "htmllang"}
    read = ForwardIndex.retrieve_docs_by_id

    def without_fields(self, doc_ids, all_fields=False):
        return [{k: v for k, v in doc.items() if k not in absent} for doc in read(self, doc_ids, all_fields)]

    monkeypatch.setattr(ForwardIndex, "retrieve_docs_by_id", without_fields)
    add_feats(run_dir, delete_existing=True)
    err = capsys.readouterr().err
    reported = [line.split(":")[0].split(" / ")[0].strip() for line in err.splitlines() if line.startswith("   ")]
    assert set(reported) == absent and "the language of the corpus is not known" in err
    feats, expected = DocFeatures(run_dir), json.loads(json.dumps(expected_records()))
    skipped = {"jql_mean", "lang_top", "lang_prob", "seg_lang_ratio", "html_lang"}
    assert feats.params["lang_code"] is None
    assert {r["id"]: r for r in feats} == {name: {k: None if k in skipped else v for k, v in r.items()} for name, r in expected.items()}
    # The language can be given; the features that only need it are then there.
    add_feats(run_dir, lang_code="nob_Latn", delete_existing=True)
    assert {r["id"]: r["seg_lang_ratio"] for r in DocFeatures(run_dir)} == {name: r["seg_lang_ratio"] for name, r in expected.items()}


def test_urls_of_the_members(run_dir, in_process, tmp_path, monkeypatch):
    """With or without features; the corpus is read once for a batch, and only if needed."""
    urls = {name: run_doc(nr).get("u") for nr, (name, _) in enumerate(SMALL_DOCS) if name in CLUSTERED}
    assert urls["pair-b"] is None and urls["orig"] == "http://www.site0.no/2015/06/01/x"
    monkeypatch.setattr(clusters, "TEXT_CHUNK", 3)
    with ClusteringResults.read_from_dir(run_dir) as results:
        reads = []
        read = results.index.retrieve_docs_by_id
        monkeypatch.setattr(results.index, "retrieve_docs_by_id", lambda doc_ids, **options: reads.append(len(doc_ids)) or read(doc_ids, **options))

        def check(**options):
            reads.clear()
            found = [m for cluster in results.iter_clusters() for m in cluster.get_members(include_url=True, **options)]
            assert {m.name for m in found} == CLUSTERED and all(m.url == urls[m.name] for m in found)
            return list(reads)

        assert check() == [3, 3, 1]
        assert check(include_texts=True) == [7] and check(include_exact_bounds=True) == [7]
        assert all(m.url is None for cluster in results.iter_clusters() for m in cluster.get_members(include_texts=True))  # not asked for

        path = str(tmp_path / "clusters.jsonl")
        results.write_clusters(path, include_url=True)
        with open(path, "rb") as f:
            docs = [d for line in f for d in json.loads(line)["docs"]]
        assert {d["id"] for d in docs} == CLUSTERED and all(d["url"] == urls[d["id"]] for d in docs)

        results.add_feats(**NO_DATES)
        assert check(include_feats=True) == []
