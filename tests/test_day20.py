import json
import tempfile
import unittest
from pathlib import Path

from src.rag.evaluation import evaluate_day20, load_evaluation_dataset, retrieval_metrics
from src.rag.retrieval import CrossEncoderReranker, HybridRetriever, KeywordIndex


class FakeKnowledgeBase:
    def __init__(self, chunks, vector_order):
        self.chunks = chunks
        self.vector_order = vector_order
        self.size = len(chunks)

    def search(self, query, top_k):
        by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}
        results = []
        for rank, chunk_id in enumerate(self.vector_order[:top_k], start=1):
            chunk = dict(by_id[chunk_id])
            chunk.update(rank=rank, score=1.0 / rank)
            results.append(chunk)
        return results


class FakeReranker:
    def rerank(self, query, candidates, top_k=None):
        results = [dict(item) for item in candidates[:top_k]]
        for rank, item in enumerate(results, start=1):
            item["rank"] = rank
            item["rerank_score"] = 1.0 / rank
        return results


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {
                "chunk_id": "product-a::chunk-0",
                "doc_id": "product-a",
                "title": "Wireless earbuds",
                "text": "Wireless earbuds with a long battery life.",
            },
            {
                "chunk_id": "product-b::chunk-0",
                "doc_id": "product-b",
                "title": "Wired headphones",
                "text": "Wired headphones with a padded headband.",
            },
        ]

    def test_keyword_search_finds_exact_match(self):
        results = KeywordIndex(self.chunks).search("wireless earbuds", top_k=1)

        self.assertEqual(results[0]["doc_id"], "product-a")
        self.assertEqual(results[0]["keyword_rank"], 1)

    def test_hybrid_search_fuses_dense_and_keyword_ranks(self):
        knowledge_base = FakeKnowledgeBase(
            self.chunks,
            vector_order=["product-b::chunk-0", "product-a::chunk-0"],
        )

        results = HybridRetriever(knowledge_base).search(
            "wireless earbuds", candidate_k=2
        )

        self.assertEqual(results[0]["doc_id"], "product-a")
        self.assertEqual(results[0]["retrieval_method"], "hybrid")
        self.assertEqual(results[0]["dense_rank"], 2)
        self.assertEqual(results[0]["keyword_rank"], 1)

    def test_cross_encoder_reranks_candidates(self):
        class FakeModel:
            def predict(self, pairs, show_progress_bar=False):
                return [0.1, 0.9]

        candidates = [dict(self.chunks[0], rank=1), dict(self.chunks[1], rank=2)]
        results = CrossEncoderReranker("fake-model", model=FakeModel()).rerank(
            "which product?", candidates, top_k=2
        )

        self.assertEqual(results[0]["doc_id"], "product-b")
        self.assertEqual(results[0]["rank"], 1)
        self.assertEqual(results[0]["candidate_rank"], 2)

    def test_retrieval_metrics_measure_recall_and_reciprocal_rank(self):
        metrics = retrieval_metrics(
            [
                {
                    "relevant_doc_ids": ["product-a"],
                    "retrieved": [
                        {"doc_id": "product-b"},
                        {"doc_id": "product-a"},
                    ],
                },
                {
                    "relevant_doc_ids": ["product-c"],
                    "retrieved": [{"doc_id": "product-c"}],
                },
            ],
            top_k=2,
        )

        self.assertEqual(metrics["recall_at_2"], 1.0)
        self.assertEqual(metrics["mrr_at_2"], 0.75)

    def test_retrieval_only_evaluation_writes_comparison(self):
        dataset = load_evaluation_dataset()
        chunks = [
            {
                "chunk_id": f"{row['relevant_doc_ids'][0]}::chunk-0",
                "doc_id": row["relevant_doc_ids"][0],
                "title": row["reference_answer"],
                "text": row["reference_answer"],
            }
            for row in dataset
        ]
        knowledge_base = FakeKnowledgeBase(
            chunks,
            vector_order=[chunk["chunk_id"] for chunk in chunks],
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            report_path = Path(temp_dir) / "day20.json"
            report = evaluate_day20(
                knowledge_base=knowledge_base,
                reranker=FakeReranker(),
                output_path=report_path,
                run_ragas=False,
            )
            saved_report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(report["dataset_size"], 6)
        self.assertEqual(len(report["configurations"]), 2)
        self.assertIn(report["selection"]["name"], {
            "day19_vector_baseline",
            "day20_hybrid_reranked",
        })
        self.assertEqual(saved_report["selection"], report["selection"])


if __name__ == "__main__":
    unittest.main()
