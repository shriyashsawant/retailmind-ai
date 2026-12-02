"""Grounded support chatbot with configurable retrieval and re-ranking."""

from __future__ import annotations

from pathlib import Path

from ..config import RAG_CANDIDATE_K, RAG_INDEX_DIR, RAG_RERANKER_MODEL, RAG_TOP_K
from ..rag.grounded import GroundedRAGAssistant
from .client import LLMClient


class GroundedSupportChatbot(GroundedRAGAssistant):
    """Compatibility wrapper for the assistant service.

    It keeps the old chatbot shape (`ask`, `reset`, `conversation_history`) but
    answers are grounded in retrieved knowledge-base passages.
    """

    def __init__(
        self,
        llm=None,
        knowledge_base=None,
        index_dir=RAG_INDEX_DIR,
        top_k=RAG_TOP_K,
        embedder=None,
        max_history=10,
        catalog_path=None,
        retrieval_mode="vector",
        rerank=False,
        candidate_k=RAG_CANDIDATE_K,
        reranker=None,
        reranker_model=RAG_RERANKER_MODEL,
    ):
        super().__init__(
            llm=llm or LLMClient(),
            knowledge_base=knowledge_base,
            index_dir=index_dir,
            top_k=top_k,
            embedder=embedder,
            retrieval_mode=retrieval_mode,
            rerank=rerank,
            candidate_k=candidate_k,
            reranker=reranker,
            reranker_model=reranker_model,
        )
        self.max_history = max_history
        # Keep catalog_path attribute for service caching compatibility.
        self.catalog_path = Path(catalog_path) if catalog_path else None

    def ask(self, question, product_id=None, top_k=None, include_sources=False):
        # product_id is accepted for API compatibility; retrieval is semantic.
        result = super().ask(question, top_k=top_k, include_sources=True)
        if product_id:
            result["product_id"] = product_id
        if include_sources:
            return result
        return result["answer"]
