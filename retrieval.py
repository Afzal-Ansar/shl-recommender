"""Retrieval layer. Loaded once at startup; pure Python at request time (no LLM).

Dense FAISS search gives semantic candidates; the structured re-rank breaks ties
within a semantic cluster using intent signals (test_type, job_level, language,
duration, drops). This is what disambiguates near-duplicate products
(e.g. the four "Excel" variants).
"""
from __future__ import annotations
import json
from functools import lru_cache

import config
from models import CatalogItem, ExtractResult

_store = None
_items: list[CatalogItem] = []
_by_id: dict[str, CatalogItem] = {}
_urls: set[str] = set()


def load_artifacts() -> None:
    """Called at FastAPI startup. Loads metadata + FAISS index into module globals."""
    global _store, _items, _by_id, _urls
    with open(config.ARTIFACTS_DIR / "metadata.json", "r", encoding="utf-8") as f:
        _items = [CatalogItem(**d) for d in json.load(f)]
    _by_id = {it.entity_id: it for it in _items}
    _urls = {it.url for it in _items}

    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS

    emb = HuggingFaceEmbeddings(
        model_name=config.EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
    _store = FAISS.load_local(
        str(config.ARTIFACTS_DIR), emb, allow_dangerous_deserialization=True
    )


def catalog_urls() -> set[str]:
    return _urls


def item_by_id(entity_id: str) -> CatalogItem | None:
    return _by_id.get(entity_id)


def build_query(ex: ExtractResult) -> str:
    parts = [ex.retrieval_query] + ex.slots.skills + ex.adds
    if ex.slots.role:
        parts.append(ex.slots.role)
    if ex.slots.seniority:
        parts.append(ex.slots.seniority)
    return " ".join(p for p in parts if p).strip() or (ex.slots.role or "assessment")


def _rerank_score(item: CatalogItem, base: float, ex: ExtractResult) -> float:
    score = base
    if ex.slots.test_type_prefs and any(p in item.test_type for p in ex.slots.test_type_prefs):
        score += 0.15
    if ex.slots.job_level and ex.slots.job_level in item.job_levels:
        score += 0.10
    if ex.slots.language:
        if ex.slots.language in item.languages:
            score += 0.10
    if ex.slots.time_constraint == "short" and item.duration_bucket == "short":
        score += 0.05
    drop_terms = [d.lower() for d in ex.drops]
    if drop_terms and any(d in item.name.lower() for d in drop_terms):
        score -= 0.50
    return score


def retrieve(ex: ExtractResult, k_dense: int | None = None, k_out: int | None = None) -> list[CatalogItem]:
    if _store is None:
        raise RuntimeError("Artifacts not loaded. Call load_artifacts() at startup.")
    k_dense = k_dense or config.K_DENSE
    k_out = k_out or config.K_OUT
    query = build_query(ex)
    hits = _store.similarity_search_with_score(query, k=k_dense)

    scored = []
    for doc, dist in hits:
        # FAISS returns L2-ish distance on normalized vectors; smaller = closer.
        base = 1.0 / (1.0 + float(dist))
        item = CatalogItem(**doc.metadata)
        scored.append((item, _rerank_score(item, base, ex)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [it for it, _ in scored[:k_out]]
