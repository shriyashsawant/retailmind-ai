"""Grounded RAG question answering over the RetailMind knowledge base.

The assistant retrieves relevant chunks from FAISS, asks the LLM to answer only
from that context, and returns the supporting passages for verification.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from ..config import (
    RAG_CANDIDATE_K,
    RAG_INDEX_DIR,
    RAG_RERANKER_MODEL,
    RAG_TOP_K,
)
from .index import load_knowledge_base
from .retrieval import CrossEncoderReranker, HybridRetriever

RAG_SYSTEM_PROMPT = """You are the RetailMind grounded support assistant.
Answer customer and staff questions using only the retrieved context below.

Rules:
- Use only facts from the retrieved context. Do not use outside knowledge.
- If the context does not contain the answer, say clearly: "I don't have enough information in the knowledge base to answer that." Then suggest contacting a support specialist if appropriate.
- Keep answers concise, practical, and trustworthy.
- Cite sources by including the source labels in brackets at the end of relevant sentences, for example [policy-returns] or [product-RM-AUDIO-01].
- Do not invent prices, policies, features, dates, or product details.

Retrieved context:
{context}
"""

RAG_USER_PROMPT = """Question: {question}

Answer from the retrieved context only."""


@dataclass
class GroundedAnswer:
    question: str
    answer: str
    sources: list[dict]
    context: str

    def as_dict(self):
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": self.sources,
            "context": self.context,
        }


def format_context(chunks):
    """Format retrieved chunks into a prompt context block with source labels."""
    if not chunks:
        return "No relevant documents were retrieved."
    blocks = []
    for chunk in chunks:
        label = chunk.get("doc_id") or chunk.get("chunk_id") or "source"
        title = chunk.get("title", "Untitled")
        source = chunk.get("source", "unknown")
        text = chunk.get("text", "").strip()
        blocks.append(f"[{label}] {title} ({source})\n{text}")
    return "\n\n".join(blocks)


def format_sources(chunks):
    """Return compact source records for UI/CLI verification."""
    sources = []
    for chunk in chunks:
        sources.append(
            {
                "rank": chunk.get("rank"),
                "score": chunk.get("score"),
                "retrieval_method": chunk.get("retrieval_method"),
                "dense_rank": chunk.get("dense_rank"),
                "dense_score": chunk.get("dense_score"),
                "keyword_rank": chunk.get("keyword_rank"),
                "keyword_score": chunk.get("keyword_score"),
                "candidate_rank": chunk.get("candidate_rank"),
                "rerank_score": chunk.get("rerank_score"),
                "doc_id": chunk.get("doc_id"),
                "chunk_id": chunk.get("chunk_id"),
                "title": chunk.get("title"),
                "source": chunk.get("source"),
                "text": chunk.get("text"),
                "metadata": chunk.get("metadata", {}),
            }
        )
    return sources


def build_rag_prompt():
    return ChatPromptTemplate.from_messages(
        [("system", RAG_SYSTEM_PROMPT), ("user", RAG_USER_PROMPT)]
    )


class GroundedRAGAssistant:
    """Simple retrieval-grounded assistant using LangChain + LangGraph."""

    def __init__(
        self,
        llm=None,
        knowledge_base=None,
        index_dir=RAG_INDEX_DIR,
        top_k=RAG_TOP_K,
        embedder=None,
        retrieval_mode="vector",
        rerank=False,
        candidate_k=RAG_CANDIDATE_K,
        reranker=None,
        reranker_model=RAG_RERANKER_MODEL,
    ):
        from ..assistant.client import LLMClient

        if retrieval_mode not in {"vector", "hybrid"}:
            raise ValueError("retrieval_mode must be 'vector' or 'hybrid'")
        self.llm = llm or LLMClient()
        self.index_dir = index_dir
        self.top_k = top_k
        self.retrieval_mode = retrieval_mode
        self.rerank_enabled = bool(rerank)
        self.candidate_k = max(int(candidate_k), int(top_k))
        self.reranker_model = reranker_model
        self._reranker = reranker
        self._hybrid_retriever = None
        self.embedder = embedder
        self._knowledge_base = knowledge_base
        self.history = []
        self.prompt = build_rag_prompt()
        self.graph = self._build_graph()

    @property
    def knowledge_base(self):
        if self._knowledge_base is None:
            self._knowledge_base = load_knowledge_base(directory=self.index_dir, embedder=self.embedder)
        return self._knowledge_base

    def _build_graph(self):
        graph = StateGraph(dict)

        def retrieve(state):
            chunks = self.retrieve(state["question"], top_k=state["top_k"])
            return {"question": state["question"], "chunks": chunks, "context": format_context(chunks)}

        def generate(state):
            messages = self.prompt.invoke({"context": state["context"], "question": state["question"]}).to_messages()
            answer = self.llm.chat(messages)
            return {"question": state["question"], "chunks": state["chunks"], "context": state["context"], "answer": answer}

        graph.add_node("retrieve", retrieve)
        graph.add_node("generate", generate)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", END)
        return graph.compile()

    def _get_hybrid_retriever(self):
        if self._hybrid_retriever is None:
            self._hybrid_retriever = HybridRetriever(self.knowledge_base)
        return self._hybrid_retriever

    def _get_reranker(self):
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(self.reranker_model)
        return self._reranker

    def retrieve(self, question, top_k=None):
        question = str(question or "").strip()
        if not question:
            raise ValueError("question must not be empty")
        result_k = self.top_k if top_k is None else max(1, int(top_k))

        if self.retrieval_mode == "hybrid":
            candidate_k = min(max(result_k, self.candidate_k), self.knowledge_base.size)
            candidates = self._get_hybrid_retriever().search(
                question, candidate_k=candidate_k
            )
        else:
            candidate_k = result_k
            if self.rerank_enabled:
                candidate_k = min(max(result_k, self.candidate_k), self.knowledge_base.size)
            candidates = self.knowledge_base.search(question, top_k=candidate_k)

        if self.rerank_enabled:
            return self._get_reranker().rerank(question, candidates, top_k=result_k)
        return candidates[:result_k]

    def ask(self, question, top_k=None, include_sources=True):
        question = str(question or "").strip()
        if not question:
            raise ValueError("question must not be empty")
        state = self.graph.invoke({"question": question, "top_k": top_k or self.top_k})
        result = GroundedAnswer(
            question=question,
            answer=state["answer"],
            sources=format_sources(state["chunks"]),
            context=state["context"],
        )
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": result.answer})
        if include_sources:
            return result.as_dict()
        return result.answer

    def reset(self):
        self.history.clear()

    @property
    def conversation_history(self):
        return [dict(turn) for turn in self.history]
