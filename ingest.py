"""Build-time ingestion. Run once; bakes artifacts/ into the image.

    python ingest.py [--catalog data/catalog.json]

Outputs:
    artifacts/index.faiss + artifacts/index.pkl   (FAISS store, via save_local)
    artifacts/metadata.json                        (normalized items, source of truth)
"""
from __future__ import annotations
import argparse
import json
from collections import Counter

import config
from catalog import load_catalog


def build_embed_text(item) -> str:
    # Name repeated so exact product-name queries ("OPQ32r", "Docker") rank their own item.
    return (
        f"{item.name}. {item.name}. {', '.join(item.keys)}. "
        f"{item.description} Levels: {', '.join(item.job_levels)}."
    )


def print_distributions(items):
    print(f"\n{len(items)} items normalized")
    tt = Counter(item.test_type for item in items)
    db = Counter(item.duration_bucket for item in items)
    langs = Counter(l for item in items for l in item.languages)
    reports = sum(1 for item in items if item.is_report)
    print("\ntest_type (top 12):")
    for k, v in tt.most_common(12):
        print(f"  {k or '(none)':<12} {v}")
    print("\nduration_bucket:")
    for k, v in db.most_common():
        print(f"  {k:<10} {v}")
    print(f"\nreports: {reports}  |  instruments: {len(items) - reports}")
    print("\nlanguages (top 8):")
    for k, v in langs.most_common(8):
        print(f"  {k:<24} {v}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default=str(config.CATALOG_PATH))
    args = ap.parse_args()

    items = load_catalog(args.catalog)
    print_distributions(items)

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.ARTIFACTS_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump([item.model_dump() for item in items], f, ensure_ascii=False)

    # Heavy imports kept local so `catalog`/tests don't require torch.
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS

    emb = HuggingFaceEmbeddings(
        model_name=config.EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},   # cosine via inner product
    )
    texts = [build_embed_text(item) for item in items]
    metadatas = [item.model_dump() for item in items]
    store = FAISS.from_texts(texts=texts, embedding=emb, metadatas=metadatas)
    store.save_local(str(config.ARTIFACTS_DIR))
    print(f"\nSaved FAISS index + metadata to {config.ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
