import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

from src.rag.chunking import chunk_documents
from src.rag.corpus import build_corpus, load_policy_documents, load_styles_documents
from src.rag.index import VectorKnowledgeBase, build_knowledge_base
from src.rag.service import build as build_service
from src.rag.service import search as search_service
from src.rag.service import main as rag_main


class FakeEmbedder:
    """Deterministic embedder for offline tests.

    It maps a few keywords to directions so semantic-search behavior is testable
    without downloading a real sentence-transformer model.
    """

    model_name = "fake-embedder"

    def encode(self, texts):
        vectors = []
        for text in texts:
            lowered = str(text).lower()
            vector = np.zeros(6, dtype=np.float32)
            if any(word in lowered for word in ["return", "refund", "unused"]):
                vector[0] = 1.0
            if any(word in lowered for word in ["shipping", "delivery", "ship"]):
                vector[1] = 1.0
            if any(word in lowered for word in ["warranty", "defect", "claim"]):
                vector[2] = 1.0
            if any(word in lowered for word in ["headphone", "audio", "battery", "bluetooth"]):
                vector[3] = 1.0
            if any(word in lowered for word in ["coffee", "kitchen", "brew"]):
                vector[4] = 1.0
            if any(word in lowered for word in ["yoga", "fitness", "mat"]):
                vector[5] = 1.0
            if not vector.any():
                vector = np.ones(6, dtype=np.float32)
            norm = np.linalg.norm(vector)
            vectors.append(vector / norm)
        return np.asarray(vectors, dtype=np.float32)


class RagCorpusTests(unittest.TestCase):
    def test_policy_documents_include_source_metadata(self):
        docs = load_policy_documents()
        self.assertTrue(docs)
        self.assertTrue(any(doc["kind"] == "policy" for doc in docs))
        self.assertTrue(all(doc["metadata"]["source_file"] for doc in docs))

    def test_build_corpus_includes_products_and_policies(self):
        docs = build_corpus()
        kinds = {doc["kind"] for doc in docs}
        self.assertIn("product", kinds)
        self.assertIn("policy", kinds)

    def test_styles_documents_missing_file_returns_empty(self):
        docs = load_styles_documents(styles_path="data/does-not-exist/styles.csv")
        self.assertEqual(docs, [])


class ChunkingTests(unittest.TestCase):
    def test_chunk_documents_preserves_metadata_and_overlap(self):
        docs = [
            {
                "doc_id": "doc-1",
                "source": "policy",
                "kind": "policy",
                "title": "Returns",
                "text": " ".join(["return policy"] * 80),
                "metadata": {"policy_id": "returns"},
            }
        ]
        chunks = chunk_documents(docs, chunk_size=120, chunk_overlap=30)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0]["metadata"]["policy_id"], "returns")
        self.assertTrue(chunks[0]["chunk_id"].startswith("doc-1::chunk-"))
        tail = set(chunks[0]["text"].split()[-5:])
        head = set(chunks[1]["text"].split()[:8])
        self.assertTrue(tail & head)

    def test_chunk_overlap_must_be_smaller_than_size(self):
        with self.assertRaises(ValueError):
            chunk_documents([{"doc_id": "d", "text": "hello"}], chunk_size=10, chunk_overlap=10)


class IndexTests(unittest.TestCase):
    def _build_kb(self, tmp):
        return build_knowledge_base(
            catalog_path="data/raw/product_catalog.json",
            styles_path=Path(tmp) / "missing-styles.csv",
            chunk_size=180,
            chunk_overlap=30,
            embedder=FakeEmbedder(),
        )

    def test_build_search_and_persist_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            kb = self._build_kb(tmp)
            results = kb.search("How do I return an unused item?", top_k=2)
            self.assertTrue(results)
            self.assertEqual(results[0]["rank"], 1)
            self.assertIn("score", results[0])
            self.assertIn(results[0]["kind"], {"policy", "brand_voice", "product"})

            index_dir = Path(tmp) / "rag_index"
            kb.save(index_dir)
            self.assertTrue((index_dir / "index.faiss").exists())
            self.assertTrue((index_dir / "chunks.jsonl").exists())
            self.assertTrue((index_dir / "meta.json").exists())

            loaded = VectorKnowledgeBase.load(index_dir, embedder=FakeEmbedder())
            loaded_results = loaded.search("wireless headphones battery", top_k=1)
            self.assertEqual(len(loaded_results), 1)
            self.assertEqual(loaded_results[0]["metadata"].get("product_id"), "RM-AUDIO-01")

    def test_search_rejects_empty_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            kb = self._build_kb(tmp)
            with self.assertRaises(ValueError):
                kb.search("   ")


class ServiceTests(unittest.TestCase):
    def test_build_and_search_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = Path(tmp) / "rag_index"
            artifact = build_service(
                index_dir=index_dir,
                catalog_path="data/raw/product_catalog.json",
                styles_path=Path(tmp) / "missing-styles.csv",
                chunk_size=180,
                chunk_overlap=30,
                embedder=FakeEmbedder(),
            )
            self.assertEqual(artifact["index_dir"], str(index_dir))
            self.assertGreater(artifact["chunks"], 0)

            results = search_service(
                "shipping delivery time",
                top_k=2,
                index_dir=index_dir,
                embedder=FakeEmbedder(),
            )
            self.assertTrue(results)
            self.assertTrue(any("shipping" in r["text"].lower() for r in results))

    def test_cli_build_and_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = Path(tmp) / "rag_index"
            buffer = io.StringIO()
            with mock.patch("src.rag.service.build_knowledge_base") as mock_build:
                mock_build.return_value = build_knowledge_base(
                    catalog_path="data/raw/product_catalog.json",
                    styles_path=Path(tmp) / "missing-styles.csv",
                    chunk_size=180,
                    chunk_overlap=30,
                    embedder=FakeEmbedder(),
                )
                with redirect_stdout(buffer):
                    code = rag_main(
                        [
                            "build",
                            "--index-dir",
                            str(index_dir),
                            "--catalog",
                            "data/raw/product_catalog.json",
                            "--styles",
                            str(Path(tmp) / "missing-styles.csv"),
                            "--chunk-size",
                            "180",
                            "--chunk-overlap",
                            "30",
                        ]
                    )
            self.assertEqual(code, 0)
            self.assertIn("Built knowledge base", buffer.getvalue())
            self.assertTrue((index_dir / "index.faiss").exists())

            results = search_service(
                "warranty defect", index_dir=index_dir, embedder=FakeEmbedder()
            )
            self.assertTrue(results)


if __name__ == "__main__":
    unittest.main()
