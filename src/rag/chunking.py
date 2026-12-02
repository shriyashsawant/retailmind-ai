"""Split corpus documents into retrieval-friendly chunks."""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..config import RAG_CHUNK_OVERLAP, RAG_CHUNK_SIZE


def chunk_documents(documents, chunk_size=RAG_CHUNK_SIZE, chunk_overlap=RAG_CHUNK_OVERLAP):
    """Split documents into overlapping chunks while preserving metadata.

    Overlap keeps context from being cut at an unlucky boundary. Metadata is
    copied onto every chunk so a search hit can be traced back to its source.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for document in documents:
        text = " ".join(str(document.get("text", "")).split())
        if not text:
            continue
        pieces = splitter.split_text(text)
        for chunk_index, piece in enumerate(pieces):
            chunks.append(
                {
                    "chunk_id": f"{document['doc_id']}::chunk-{chunk_index}",
                    "doc_id": document["doc_id"],
                    "chunk_index": chunk_index,
                    "text": piece,
                    "source": document.get("source"),
                    "kind": document.get("kind"),
                    "title": document.get("title"),
                    "metadata": dict(document.get("metadata", {})),
                }
            )
    return chunks
