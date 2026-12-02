"""RetailMind AI — Day 18 RAG foundations (chunk, embed, vector search)."""

from .chunking import chunk_documents
from .corpus import build_corpus, load_policy_documents, load_product_documents, load_styles_documents
from .grounded import GroundedRAGAssistant, format_context, format_sources
from .evaluation import evaluate_day20, load_evaluation_dataset, retrieval_metrics
from .index import VectorKnowledgeBase, build_knowledge_base, load_knowledge_base
from .retrieval import CrossEncoderReranker, HybridRetriever, KeywordIndex
from .service import build, main, search

__all__ = [
    "GroundedRAGAssistant",
    "CrossEncoderReranker",
    "HybridRetriever",
    "KeywordIndex",
    "VectorKnowledgeBase",
    "build",
    "build_corpus",
    "build_knowledge_base",
    "chunk_documents",
    "format_context",
    "format_sources",
    "evaluate_day20",
    "load_evaluation_dataset",
    "load_knowledge_base",
    "load_policy_documents",
    "load_product_documents",
    "load_styles_documents",
    "main",
    "search",
    "retrieval_metrics",
]
