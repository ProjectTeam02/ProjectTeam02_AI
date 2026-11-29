"""Pre-refactor import paths stay working re-export shims.

Tests and application code import the canonical modules. These checks keep the
documented compatibility paths (docs/directory_structure.md) from silently
breaking for older scripts and notebooks.
"""

from __future__ import annotations

import importlib

import pytest

SHIMS = {
    "app.ingestion.bok_terms_loader": "app.rag.ingestion.bok_terms_loader",
    "app.ingestion.document_loader": "app.rag.ingestion.document_loader",
    "app.ingestion.mentor_dataset": "app.question_generation.dataset",
    "app.rag.llamaindex.embedding_model": "app.rag.indexing.embedding_model",
    "app.rag.llamaindex.index_manager": "app.rag.indexing.index_manager",
    "app.rag.llamaindex.indexer": "app.rag.indexing.indexer",
    "app.rag.llamaindex.llm_factory": "app.rag.indexing.llm_factory",
    "app.rag.llamaindex.retriever": "app.rag.retrieval.llamaindex_retriever",
    "app.rag.llamaindex.vector_store": "app.rag.indexing.vector_store",
    "app.rag.pipelines.multiturn_rag": "app.rag.pipeline",
    "app.rag.query.query_rewriter": "app.rag.retrieval.query_rewriter",
    "app.db.repositories.rag_repository": "app.repositories.rag_repository",
    "app.services.question_generation": "app.question_generation.generator",
    "app.api.routes.health": "app.api.v1.routers.health",
    "app.api.routes.tutor": "app.api.v1.routers.tutor",
}


def _public_names(module) -> list[str]:
    exported = getattr(module, "__all__", None)
    if exported is not None:
        return list(exported)
    return [
        name
        for name, value in vars(module).items()
        if not name.startswith("_")
        and getattr(value, "__module__", None) == module.__name__
    ]


@pytest.mark.parametrize(("shim_path", "canonical_path"), sorted(SHIMS.items()))
def test_shim_reexports_canonical_objects(shim_path, canonical_path):
    shim = importlib.import_module(shim_path)
    canonical = importlib.import_module(canonical_path)
    names = _public_names(canonical) if not hasattr(shim, "__all__") else shim.__all__
    assert names, f"{canonical_path} exposes no public names to compare"
    for name in names:
        assert getattr(shim, name) is getattr(canonical, name), f"{shim_path}.{name}"
