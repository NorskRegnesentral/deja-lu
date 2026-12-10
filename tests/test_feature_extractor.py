"""Tests of deja_lu.feature_extractor on a small synthetic HPLT-like corpus (two
compressed files), a tiny fake Common Crawl web graph release and a fake language
identification model: corpus scanning, text features, the web graph reduction and
lookups, and the two-phase, lock-based feature run (incl. resuming).
"""

import gzip
import json
import os

import numpy as np
import pytest
import zstandard

from deja_lu import feature_extractor as fe
from deja_lu.feature_extractor import FeatureExtractor, WebGraph, hostname, read_features, registered_domain, reverse_host, url_date

NOB = "Dette er en lang tekst på norsk bokmål som handler om forskning og utvikling. " * 6
ENG = "This is a long text in English about research and development in Norway. " * 6

# (id, host, path, extra fields); the texts are NOB (clusters A, B) or ENG (cluster C)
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
CLUSTERS = [
    {"id": "A", "docs": [{"id": "doc-a1", "start": 12, "end": 200}, {"id": "doc-a2", "start": 12, "end": 200},
                         {"id": "doc-a3", "start": 12, "end": 200}]},
    {"id": "B", "docs": ["doc-b1", "doc-b2", "doc-missing"]},
    {"id": "C", "docs": [{"id": "doc-c1", "start": 12, "end": 300}, {"id": "doc-c2", "start": 12, "end": 300}]},
    {"id": "D", "docs": ["doc-missing-1", "doc-missing-2"]},
]


def make_doc(doc_id, host, path, extra, text):
    doc = {
        "text": "Innledning.\n" + text,
        "xml": "<doc><main><p>" + text + "</p></main></doc>",
        "f": "./WIDE-20150618095518-crawl805/WIDE-20150618101201-05801.warc.gz",
        "u": f"http://{host}{path}",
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
    docs = [make_doc(*spec, text=ENG if spec[0].startswith("doc-c") else NOB) for spec in DOCS]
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


# -- helpers and scanning


def test_host_helpers():
    assert hostname("http://www.yr.no/stad/Noreg/") == "www.yr.no"
    assert hostname("https://Example.COM.:8080/x") == "example.com"
    assert hostname(None) is None and hostname("not a url") is None
    assert reverse_host("www.yr.no") == "no.yr.www"
    assert registered_domain("www.bbc.co.uk") == "bbc.co.uk" and registered_domain("news.vg.no") == "vg.no"
    assert url_date("http://x.no/2015/06/18/varsel") == "2015-06-18"
    assert url_date("http://x.no/blog/2021-03/post") == "2021-03"
    assert url_date("http://x.no/item/123456") is None


def test_scan_file(corpus, tmp_path):
    hosts = set()
    found = list(fe.scan_file(corpus[0], {b"doc-a3", b"nope"}, hosts, fields_to_skip=("xml",)))
    assert [(k, d["id"]) for k, d in found] == [("doc-a3", "doc-a3")] and "xml" not in found[0][1]
    assert hosts == {"www.yr.no", "blog.example.com", "news.vg.no"}
    # an "id" inside the text or a nested object neither hides the real id nor passes for it
    tricky = {"text": 'he said "id": "fake"', "meta": {"id": "inner"}, "id": "outer"}
    path = write_zst(tmp_path / "tricky.jsonl.zst", [tricky, {"id": 12, "text": "numeric id"}])
    assert [k for k, _ in fe.scan_file(path, {b"outer", b"12"})] == ["outer", "12"]
    assert list(fe.scan_file(path, {b"inner", b"fake"})) == []
    assert fe.collect_corpus_hosts(corpus, n_workers=2) == CORPUS_HOSTS


def test_stream_from_corpus(corpus, extractor):
    for n_workers in (1, 2):
        docs = list(extractor.stream_from_corpus(["doc-a2", "doc-c1", "doc-missing", "doc-b2"], corpus, n_workers=n_workers))
        assert sorted(d["id"] for d in docs) == ["doc-a2", "doc-b2", "doc-c1"] and all("xml" not in d for d in docs)
    assert "xml" in next(extractor.stream_from_corpus(["doc-a1"], corpus, fields_to_skip=(), n_workers=1))
    assert list(extractor.stream_from_corpus([], corpus)) == []


# -- language and text features


def test_verify_lang(extractor):
    assert extractor.verify_lang(NOB) and not extractor.verify_lang(ENG) and extractor.verify_lang(ENG, "eng_Latn")
    assert extractor.predict_lang(NOB) == ("nob_Latn", pytest.approx(0.95)) and extractor.predict_lang("  ") == (None, 0.0)


def test_extract_text_feats(extractor):
    doc = make_doc(*DOCS[0], text=NOB)
    feats = extractor.extract_text_feats(doc)
    assert feats["host"] == "www.yr.no" and feats["tld"] == "no" and feats["url_depth"] == 4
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


# -- clusters and the run


def test_memberships_of():
    memberships = fe.memberships_of(CLUSTERS)
    assert memberships[b"doc-a1"] == [(0, 12, 200)] and memberships[b"doc-b2"] == [(1, -1, -1)]
    assert memberships[b"doc-missing-2"] == [(3, -1, -1)] and len(memberships) == 10
    assert fe.memberships_of([]) == {}


def record(doc_id, host, passage_lang="nob_Latn", prob=0.95, span_chars=100):
    return {"doc_id": doc_id, "span": [0, span_chars], "span_chars": span_chars, "passage_lang": passage_lang,
            "passage_lang_prob": prob, "feats": {"host": host}}


def test_cluster_feats(extractor):
    records = [record("doc-a1", "www.yr.no"), record("doc-a2", "blog.example.com", span_chars=50)]
    result = extractor.cluster_feats({"id": "A", "docs": ["doc-a1", "doc-a2", "doc-gone"]}, records)
    assert result["lang_ok"] and result["passage_lang"] == "nob_Latn" and result["missing"] == ["doc-gone"]
    assert result["docs"]["doc-a1"]["host_feats"]["found"] and result["links"] == [["doc-a2", "doc-a1"]]
    # the language check uses the longest passage
    records = [record("doc-c1", "www.bbc.co.uk", "eng_Latn", 0.0, span_chars=300), record("doc-c2", "www.yr.no")]
    assert extractor.cluster_feats({"id": "C", "docs": ["doc-c1", "doc-c2"]}, records)["skipped"] == "lang"
    assert extractor.cluster_feats({"id": "D", "docs": ["x"]}, [])["skipped"] == "no_docs"


def check_results(out_dir):
    results = {r["cluster_id"]: r for r in read_features(out_dir)}
    assert sorted(results) == ["A", "B", "C", "D"]
    a, b = results["A"], results["B"]
    assert a["lang_ok"] and a["n_found"] == 3 and a["missing"] == []
    assert a["docs"]["doc-a1"]["span"] == [12, 200] and a["docs"]["doc-a1"]["span_chars"] == 188
    assert a["docs"]["doc-a1"]["host_feats"]["found"] and a["docs"]["doc-a1"]["url"].startswith("http://www.yr.no")
    assert sorted(map(tuple, a["links"])) == [("doc-a1", "doc-a3"), ("doc-a2", "doc-a1"), ("doc-a3", "doc-a1")]
    assert b["lang_ok"] and b["n_found"] == 2 and b["missing"] == ["doc-missing"] and b["links"] == []
    assert b["docs"]["doc-b1"]["span"] is None and b["docs"]["doc-b1"]["span_chars"] == len("Innledning.\n" + NOB)
    assert not b["docs"]["doc-b2"]["host_feats"]["found"] and b["docs"]["doc-b2"]["host_feats"]["domain_hc_pos"] == 3
    assert results["C"]["skipped"] == "lang" and results["C"]["passage_lang"] == "eng_Latn" and "docs" not in results["C"]
    assert results["D"]["skipped"] == "no_docs" and results["D"]["missing"] == ["doc-missing-1", "doc-missing-2"]


@pytest.fixture
def clusters_file(tmp_path):
    with open(tmp_path / "clusters.jsonl", "w") as f:
        f.writelines(json.dumps(c) + "\n" for c in CLUSTERS)
    return str(tmp_path / "clusters.jsonl")


@pytest.mark.parametrize("n_workers", [1, 2])
def test_extract_feats(corpus, extractor, clusters_file, tmp_path, n_workers):
    out_dir = str(tmp_path / "feats")
    extractor.extract_feats(clusters_file, corpus, out_dir, n_workers=n_workers)
    check_results(out_dir)
    assert sorted(os.listdir(os.path.join(out_dir, "docs"))) == ["1_1.jsonl", "1_2.jsonl"]
    assert os.listdir(os.path.join(out_dir, "feats")) == ["0000-of-0001.jsonl"]
    assert fe.collect_hosts(out_dir) == CORPUS_HOSTS
    with open(os.path.join(out_dir, "docs", "1_1.jsonl"), "rb") as f:  # no text in the scan records
        first = json.loads(f.readline())
    assert first["passage_lang"] == "nob_Latn" and "passage" not in first and "text" not in first["feats"]
    extractor.extract_feats(clusters_file, corpus, out_dir, n_workers=n_workers)  # no-op, outputs exist
    check_results(out_dir)


def test_jobs_phases_and_resume(corpus, extractor, clusters_file, tmp_path):
    """Two jobs split the corpus files (scan) and the clusters (assemble); the
    assembly refuses to start before every file is scanned; a rerun fills the gaps."""
    out_dir = str(tmp_path / "feats")
    extractor.extract_feats(clusters_file, corpus, out_dir, phase="scan", job=1, n_jobs=2, n_workers=1)
    assert os.listdir(os.path.join(out_dir, "hosts")) == ["1_2.txt"]
    with pytest.raises(RuntimeError, match="not scanned yet"):
        extractor.extract_feats(clusters_file, corpus, out_dir, phase="assemble", job=0, n_jobs=2)
    extractor.extract_feats(clusters_file, corpus, out_dir, phase="scan", job=0, n_jobs=2, n_workers=1)
    assert sorted(os.listdir(os.path.join(out_dir, "hosts"))) == ["1_1.txt", "1_2.txt"]
    assert not os.path.isdir(os.path.join(out_dir, "feats"))
    for job in (0, 1):
        extractor.extract_feats(clusters_file, corpus, out_dir, phase="assemble", job=job, n_jobs=2)
    assert sorted(os.listdir(os.path.join(out_dir, "feats"))) == ["0000-of-0002.jsonl", "0001-of-0002.jsonl"]
    check_results(out_dir)
    with pytest.raises(ValueError, match="phase"):
        extractor.extract_feats(clusters_file, corpus, out_dir, phase="later")
