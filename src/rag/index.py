"""FAISS vector knowledge base for RetailMind RAG foundations."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

from ..config import RAG_EMBEDDING_MODEL, RAG_INDEX_DIR, RAG_TOP_K
from .chunking import chunk_documents
from .corpus import build_corpus


def _as_float32(matrix):
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    return array


def normalize_vectors(vectors):
    """L2-normalize vectors so inner product equals cosine similarity."""
    matrix = _as_float32(vectors)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class SentenceTransformerEmbedder:
    """Lazy sentence-transformers embedder with a small encode interface."""

    def __init__(self, model_name=RAG_EMBEDDING_MODEL, model=None):
        self.model_name = model_name
        self._model = model

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts):
        model = self._load()
        vectors = model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return _as_float32(vectors)


class VectorKnowledgeBase:
    """Small FAISS-backed knowledge base with saved metadata."""

    def __init__(self, index, chunks, model_name=RAG_EMBEDDING_MODEL, embedder=None):
        self.index = index
        self.chunks = list(chunks)
        self.model_name = model_name
        self.embedder = embedder or SentenceTransformerEmbedder(model_name=model_name)

    @property
    def size(self):
        return len(self.chunks)

    def search(self, query, top_k=RAG_TOP_K):
        if not str(query).strip():
            raise ValueError("Search query cannot be empty")
        if self.size == 0:
            return []
        top_k = max(1, min(int(top_k), self.size))
        query_vector = normalize_vectors(self.embedder.encode([query]))
        scores, indices = self.index.search(query_vector, top_k)

        results = []
        for rank, (score, row_index) in enumerate(zip(scores[0], indices[0]), start=1):
            if row_index < 0 or row_index >= self.size:
                continue
            chunk = dict(self.chunks[int(row_index)])
            chunk["rank"] = rank
            chunk["score"] = float(score)
            results.append(chunk)
        return results

    def save(self, directory=RAG_INDEX_DIR):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "index.faiss"))

        metadata = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_name": self.model_name,
            "size": self.size,
            "dimension": int(self.index.d),
        }
        with open(path / "meta.json", "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        with open(path / "chunks.jsonl", "w", encoding="utf-8") as handle:
            for chunk in self.chunks:
                handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        return path

    @classmethod
    def load(cls, directory=RAG_INDEX_DIR, embedder=None):
        path = Path(directory)
        index_path = path / "index.faiss"
        meta_path = path / "meta.json"
        chunks_path = path / "chunks.jsonl"
        for required in (index_path, meta_path, chunks_path):
            if not required.exists():
                raise FileNotFoundError(
                    f"Vector store is incomplete: missing {required}. "
                    "Run: python -m src.rag build"
                )

        index = faiss.read_index(str(index_path))
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        chunks = []
        with open(chunks_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    chunks.append(json.loads(line))
        model_name = meta.get("model_name", RAG_EMBEDDING_MODEL)
        return cls(
            index=index,
            chunks=chunks,
            model_name=model_name,
            embedder=embedder or SentenceTransformerEmbedder(model_name=model_name),
        )


def build_knowledge_base(
    catalog_path=None,
    styles_path=None,
    styles_limit=None,
    chunk_size=None,
    chunk_overlap=None,
    model_name=RAG_EMBEDDING_MODEL,
    embedder=None,
):
    """Build a FAISS knowledge base from corpus documents."""
    corpus_kwargs = {}
    if catalog_path is not None:
        corpus_kwargs["catalog_path"] = catalog_path
    if styles_path is not None:
        corpus_kwargs["styles_path"] = styles_path
    if styles_limit is not None:
        corpus_kwargs["styles_limit"] = styles_limit
    documents = build_corpus(**corpus_kwargs)

    chunk_kwargs = {}
    if chunk_size is not None:
        chunk_kwargs["chunk_size"] = chunk_size
    if chunk_overlap is not None:
        chunk_kwargs["chunk_overlap"] = chunk_overlap
    chunks = chunk_documents(documents, **chunk_kwargs)
    if not chunks:
        raise ValueError("No knowledge chunks were created")

    embedder = embedder or SentenceTransformerEmbedder(model_name=model_name)
    vectors = normalize_vectors(embedder.encode([chunk["text"] for chunk in chunks]))
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return VectorKnowledgeBase(index=index, chunks=chunks, model_name=model_name, embedder=embedder)


def load_knowledge_base(directory=RAG_INDEX_DIR, embedder=None):
    return VectorKnowledgeBase.load(directory=directory, embedder=embedder)
