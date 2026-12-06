"""deja-lu: tools for investigating text reuse across web documents.

    import deja_lu

    index = deja_lu.build_index("corpus.jsonl.zst", "my_index")
    entries = index.forward(index.doc_id("some-document"))
"""

from importlib import import_module

# Lazily resolved so that lightweight submodules (utils) can be imported in
# environments without the indexing dependencies (numba, psutil, ...).
_LAZY_ATTRS = {
    "build_index": ".index_builder",
    "merge_indexes": ".index_builder",
    "DiskBasedDoubleIndex": ".indexes",
}
_SUBMODULES = ("index_builder", "indexes", "utils", "winnower")

__all__ = [*_LAZY_ATTRS, *_SUBMODULES]


def __getattr__(name):
    if name in _LAZY_ATTRS:
        return getattr(import_module(_LAZY_ATTRS[name], __name__), name)
    if name in _SUBMODULES:
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
