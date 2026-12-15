<p align="center">
  <img src="assets/dejalu_logo.png" alt="Déjà lu logo" width="280"/>
</p>

# Déjà lu

**Déjà lu** (French for "already read") is a Python package for finding the text passages that are reused across the documents of a large, web-crawled corpus. It compares the documents of a corpus with each other and groups those that share a passage into *clusters*, so that you can see which passages are copied, how often, and on which web pages.

The package relies on document fingerprinting, which makes it robust to small differences between the copies (formatting, light edits, added boilerplate). Its indexes are stored on disk, so a corpus does not need to fit in memory. Déjà lu builds on [FindMyText](https://github.com/NorskRegnesentral/FindMyText): where FindMyText checks whether a given text appears in a corpus, Déjà lu looks for everything the documents of a corpus have in common.

**Work in progress.**

## Installation

Déjà lu requires Python 3.10 or later, and is installed from source:

```bash
git clone https://github.com/NorskRegnesentral/deja-lu.git
cd deja-lu
pip install -e .
```

## Quick start

The workflow has three steps: index the corpus, search for shared passages, and explore the resulting clusters.

> The heavy steps run in several processes. If you call them from a script rather than a notebook, put the calls under `if __name__ == "__main__":`.

### 1. Index the corpus

```python
import deja_lu

# one JSON object per line, with a "text" and a unique "id"
index = deja_lu.build_index("corpus.jsonl", "my_index", n_workers=4)
```

The index is written to the directory `my_index`; `deja_lu.ForwardIndex("my_index")` opens it again later. By default, all available CPUs and up to 80% of the available memory are used; set `n_workers` and `max_memory_gb` to change this.

Keep the corpus files where they are after indexing: the index only records where each document is, and the texts are read back from those files.

**Compressed files.** `.jsonl.gz` and `.jsonl.zst` files are supported, but must first be converted to a layout that allows direct access to each document. The conversion replaces the file, which remains a valid gzip or Zstandard file:

```python
deja_lu.seekable.make_seekable("corpus.jsonl.zst")
```

**Corpus split over several files.** Build one partial index per file (possibly in parallel, on different machines), then merge them:

```python
deja_lu.build_index("part1.jsonl", "partial/part1", compact_index=False)
deja_lu.build_index("part2.jsonl", "partial/part2", compact_index=False)
# ... one call per corpus file, then:
index = deja_lu.merge_indexes("partial", "my_index")
```

`compact_index=False` is required here: by default, the index drops the fingerprints found in only one document, and can then no longer be merged. Document ids must be unique across all the files.

### 2. Find the shared passages

```python
params = deja_lu.ClusteringParams(min_fragment_length=500)
deja_lu.run_clustering("my_index", "my_clusters", params)
```

`min_fragment_length` is the approximate length, in characters, from which a shared passage is reported (default: 1000). The results are written to the directory `my_clusters`. If the run is interrupted, the same call resumes it.

### 3. Explore the clusters

```python
with deja_lu.ClusteringResults.read_from_dir("my_clusters") as results:

    # The passages that a document shares with others
    for cluster in results.get_clusters("some-document"):
        print(cluster)
        for member in cluster.get_members(include_exact_bounds=True, include_texts=True, include_url=True):
            print(member.name, member.url, member.passage)

    # All the clusters, one at a time
    for cluster in results.iter_clusters(batch_size=1000):
        print(cluster.id, len(cluster), cluster.member_names)

    # Or written to a file, one JSON object per cluster
    results.write_clusters("clusters.jsonl", include_url=True)
```

Each cluster has a *representative*, the document that the others are compared with. It is an arbitrary member of the cluster, not necessarily the original source of the passage.

The options of `get_members` can be combined freely. `include_url` requires a `u` or `url` field in the corpus; without one, the URL is `None`.

### Going further

**Document features.** `add_feats` extracts metadata and features for every document that is in a cluster: URL and domain, crawl date, language, quality scores, estimated publication date, and so on. It is run once, and the features are stored with the results:

```python
with deja_lu.ClusteringResults.read_from_dir("my_clusters") as results:
    results.add_feats()
    features = results.get_doc_feats(["some-document"])[0]
    table = results.doc_feats.to_frame(["id", "url", "crawl_ts"])  # pandas DataFrame, one row per document
```

Current features are computed based on the fields made available in the files of the [HPLT](https://hplt-project.org/) corpora, listed in `deja_lu.feature_extractor.CORPUS_FIELDS`. 

**Comparing two documents.** You can also compare two indexed documents directly:

```python
comparator = deja_lu.FingerprintChainComparator("my_index")
comparator.compare("some-document", "another-document", min_fragment_length=500)
```

This returns the probability that they share a passage of at least `min_fragment_length` characters.
