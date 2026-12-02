"""Public API and CLI for the Day 18 RAG knowledge base."""

from __future__ import annotations

import argparse
import json

from ..config import (
    CATALOG_PATH,
    PRODUCT_STYLES_FILE,
    RAG_CHUNK_OVERLAP,
    RAG_CHUNK_SIZE,
    RAG_EMBEDDING_MODEL,
    RAG_INDEX_DIR,
    RAG_TOP_K,
)
from .index import build_knowledge_base, load_knowledge_base


def build(
    index_dir=RAG_INDEX_DIR,
    catalog_path=CATALOG_PATH,
    styles_path=PRODUCT_STYLES_FILE,
    styles_limit=None,
    chunk_size=RAG_CHUNK_SIZE,
    chunk_overlap=RAG_CHUNK_OVERLAP,
    model_name=RAG_EMBEDDING_MODEL,
    embedder=None,
):
    """Build and persist the vector knowledge base."""
    kb = build_knowledge_base(
        catalog_path=catalog_path,
        styles_path=styles_path,
        styles_limit=styles_limit,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        model_name=model_name,
        embedder=embedder,
    )
    kb.save(index_dir)
    return {
        "index_dir": str(index_dir),
        "model_name": kb.model_name,
        "chunks": kb.size,
        "dimension": int(kb.index.d),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "styles_path": str(styles_path),
        "styles_limit": styles_limit,
    }


def search(query, top_k=RAG_TOP_K, index_dir=RAG_INDEX_DIR, embedder=None):
    """Search the persisted knowledge base."""
    kb = load_knowledge_base(directory=index_dir, embedder=embedder)
    return kb.search(query, top_k=top_k)


def _print_results(results):
    for item in results:
        source = item.get("source")
        title = item.get("title")
        score = item.get("score", 0.0)
        print(f"{item['rank']}. [{score:.4f}] {title} ({source})")
        print(f"   {item['text']}")
        meta = item.get("metadata", {})
        if meta:
            print(f"   meta: {json.dumps(meta, ensure_ascii=False)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="RetailMind RAG knowledge base")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Build and persist the vector store")
    build_parser.add_argument("--index-dir", default=str(RAG_INDEX_DIR))
    build_parser.add_argument("--catalog", default=str(CATALOG_PATH))
    build_parser.add_argument("--styles", default=str(PRODUCT_STYLES_FILE))
    build_parser.add_argument("--styles-limit", type=int)
    build_parser.add_argument("--chunk-size", type=int, default=RAG_CHUNK_SIZE)
    build_parser.add_argument("--chunk-overlap", type=int, default=RAG_CHUNK_OVERLAP)
    build_parser.add_argument("--model", default=RAG_EMBEDDING_MODEL)

    search_parser = subparsers.add_parser("search", help="Search the vector store")
    search_parser.add_argument("query")
    search_parser.add_argument("--index-dir", default=str(RAG_INDEX_DIR))
    search_parser.add_argument("--top-k", type=int, default=RAG_TOP_K)
    search_parser.add_argument("--model", default=RAG_EMBEDDING_MODEL)

    args = parser.parse_args(argv)
    if args.command == "build":
        artifact = build(
            index_dir=args.index_dir,
            catalog_path=args.catalog,
            styles_path=args.styles,
            styles_limit=args.styles_limit,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            model_name=args.model,
        )
        print(
            f"Built knowledge base: {artifact['chunks']} chunks, "
            f"dim {artifact['dimension']} -> {artifact['index_dir']}"
        )
        return 0

    embedder = SentenceTransformerEmbedder(model_name=args.model) if args.model else None
    results = search(args.query, top_k=args.top_k, index_dir=args.index_dir, embedder=embedder)
    _print_results(results)
    return 0


class SentenceTransformerEmbedder:
    """CLI-local import shim to avoid hard dependency on module import order."""

    def __init__(self, model_name=RAG_EMBEDDING_MODEL, model=None):
        from .index import SentenceTransformerEmbedder as _Embedder

        self._impl = _Embedder(model_name=model_name, model=model)

    def encode(self, texts):
        return self._impl.encode(texts)


if __name__ == "__main__":
    raise SystemExit(main())
