"""RetailMind AI — Day 18 RAG foundations (chunk, embed, vector search)."""

from .chunking import chunk_documents
from .corpus import build_corpus, load_policy_documents, load_product_documents, load_styles_documents
from .index import VectorKnowledgeBase, build_knowledge_base, load_knowledge_base
from .service import build, main, search

__all__ = [
    "VectorKnowledgeBase",
    "build",
    "build_corpus",
    "build_knowledge_base",
    "chunk_documents",
    "load_knowledge_base",
    "load_policy_documents",
    "load_product_documents",
    "load_styles_documents",
    "main",
    "search",
]
