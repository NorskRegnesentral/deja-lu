"""deja-lu: tools for investigating text reuse across web documents.

    import deja_lu

    index = deja_lu.build_index("corpus.jsonl.zst", "my_index")
    entries = index.forward(index.doc_id("some-document"))
    df, heads = index.df[entries["fp"]], index.heads(entries["fp"][0])

    comparator = deja_lu.FingerprintChainComparator(index)
    p = comparator.compare("some-document", "another-document", min_fragment_length=500)

    deja_lu.run_clustering("my_index", "my_edges")    # text-reuse edges of the corpus
    with deja_lu.ClusteringResults.read_from_dir("my_edges") as results:
        print(results.describe())
        edges = results.get_edges("some-document")      # DataFrame: its edges, as doc1 or doc2
        clusters = results.get_clusters("some-document")  # the passages it shares, with every member
        results.write_clusters("clusters.jsonl")          # input of the feature extractor

    extractor = deja_lu.FeatureExtractor("nob_Latn", lid="openlid-v3.bin", webgraph="webgraph.npz")
    extractor.extract_feats("clusters.jsonl", ["corpus.jsonl.zst"], "my_feats")   # source features
    feats = list(deja_lu.read_features("my_feats"))
"""

from importlib import import_module

# Lazily resolved so that lightweight submodules (utils) can be imported in
# environments without the indexing dependencies (numba, psutil, ...).
_LAZY_ATTRS = {
    "build_index": ".index_builder",
    "merge_indexes": ".index_builder",
    "finalise_index": ".index_builder",
    "ForwardIndex": ".indexes",
    "NbSharedFingerprintsComparator": ".comparators",
    "FingerprintChainComparator": ".comparators",
    "ClusteringParams": ".clustering",
    "run_clustering": ".clustering",
    "read_edges": ".clustering",
    "read_run": ".clustering",
    "ClusteringResults": ".clustering",
    "FeatureExtractor": ".feature_extractor",
    "WebGraph": ".feature_extractor",
    "read_features": ".feature_extractor",
}
_SUBMODULES = ("clustering", "comparators", "feature_extractor", "index_builder", "indexes", "seekable", "utils", "winnower")

__all__ = [*_LAZY_ATTRS, *_SUBMODULES]


def __getattr__(name):
    if name in _LAZY_ATTRS:
        return getattr(import_module(_LAZY_ATTRS[name], __name__), name)
    if name in _SUBMODULES:
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
