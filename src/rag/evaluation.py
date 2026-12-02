"""Day 20 retrieval and RAG answer-quality evaluation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from ..config import (
    DAY20_EVALUATION_PATH,
    RAG_CANDIDATE_K,
    RAG_EVAL_DATASET,
    RAG_INDEX_DIR,
    RAG_RERANKER_MODEL,
    RAG_TOP_K,
)
from .grounded import GroundedRAGAssistant
from .index import load_knowledge_base
from .retrieval import CrossEncoderReranker


class _RetrievalOnlyLLM:
    """Placeholder used when the CLI is collecting retrieval-only metrics."""

    def chat(self, *_args, **_kwargs):
        raise RuntimeError("An LLM is required to generate answers for this evaluation")


def load_evaluation_dataset(path=RAG_EVAL_DATASET):
    """Load and validate the small, checked-in RetailMind Q&A set."""
    with open(path, "r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or not rows:
        raise ValueError("The RAG evaluation dataset must be a non-empty JSON list")

    for row_number, row in enumerate(rows, start=1):
        if not str(row.get("question", "")).strip():
            raise ValueError(f"Evaluation row {row_number} is missing a question")
        if not str(row.get("reference_answer", "")).strip():
            raise ValueError(f"Evaluation row {row_number} is missing a reference_answer")
        if not row.get("relevant_doc_ids"):
            raise ValueError(f"Evaluation row {row_number} is missing relevant_doc_ids")
    return rows


def retrieval_metrics(rows, top_k):
    """Compute Recall@k and MRR@k from expected document IDs and ranked chunks."""
    if not rows:
        return {f"recall_at_{top_k}": 0.0, f"mrr_at_{top_k}": 0.0}

    recall_total = 0.0
    reciprocal_rank_total = 0.0
    for row in rows:
        expected = set(row["relevant_doc_ids"])
        ranked_ids = [item.get("doc_id") for item in row["retrieved"][:top_k]]
        if expected.intersection(ranked_ids):
            recall_total += 1.0
        for rank, doc_id in enumerate(ranked_ids, start=1):
            if doc_id in expected:
                reciprocal_rank_total += 1.0 / rank
                break

    count = len(rows)
    return {
        f"recall_at_{top_k}": recall_total / count,
        f"mrr_at_{top_k}": reciprocal_rank_total / count,
    }


def _run_configuration(
    knowledge_base,
    dataset,
    name,
    retrieval_mode,
    rerank,
    top_k,
    candidate_k,
    reranker,
    llm=None,
):
    assistant = GroundedRAGAssistant(
        llm=llm or _RetrievalOnlyLLM(),
        knowledge_base=knowledge_base,
        top_k=top_k,
        retrieval_mode=retrieval_mode,
        rerank=rerank,
        candidate_k=candidate_k,
        reranker=reranker,
    )

    rows = []
    for sample in dataset:
        question = sample["question"]
        if llm is None:
            retrieved = assistant.retrieve(question, top_k=top_k)
            answer = None
            contexts = []
        else:
            result = assistant.ask(question, include_sources=True)
            retrieved = result["sources"]
            answer = result["answer"]
            contexts = [source["text"] for source in result["sources"]]

        rows.append(
            {
                "question": question,
                "reference_answer": sample["reference_answer"],
                "relevant_doc_ids": list(sample["relevant_doc_ids"]),
                "retrieved": retrieved,
                "answer": answer,
                "contexts": contexts,
            }
        )

    report_rows = []
    for row in rows:
        report_row = {
            "question": row["question"],
            "relevant_doc_ids": row["relevant_doc_ids"],
            "retrieved": [
                {
                    "rank": item.get("rank"),
                    "doc_id": item.get("doc_id"),
                    "score": item.get("score"),
                    "dense_score": item.get("dense_score"),
                    "keyword_score": item.get("keyword_score"),
                    "rerank_score": item.get("rerank_score"),
                }
                for item in row["retrieved"]
            ],
        }
        if row["answer"] is not None:
            report_row["reference_answer"] = row["reference_answer"]
            report_row["answer"] = row["answer"]
        report_rows.append(report_row)

    return {
        "name": name,
        "retrieval_mode": retrieval_mode,
        "rerank": rerank,
        "top_k": top_k,
        "candidate_k": candidate_k if rerank or retrieval_mode == "hybrid" else top_k,
        "retrieval_metrics": retrieval_metrics(rows, top_k),
        "answer_quality": None,
        "per_question": report_rows,
        "_rows": rows,
    }


def _score_with_ragas(configurations, knowledge_base, llm):
    """Score generated answers with RAGAS Faithfulness and AnswerRelevancy."""
    try:
        from ragas.embeddings import HuggingFaceEmbeddings
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics.collections import AnswerRelevancy, Faithfulness
    except ImportError as exc:
        raise RuntimeError(
            "Install the Day 20 evaluator dependency with `pip install -r requirements.txt`."
        ) from exc

    evaluator_llm = LangchainLLMWrapper(llm.as_langchain_model())
    evaluator_embeddings = HuggingFaceEmbeddings(
        model=knowledge_base.model_name,
        normalize_embeddings=True,
    )
    faithfulness = Faithfulness(llm=evaluator_llm)
    answer_relevancy = AnswerRelevancy(
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )

    for configuration in configurations:
        scored_rows = []
        for row in configuration["_rows"]:
            if not row["contexts"]:
                faith_score = 0.0
                relevancy_score = 0.0
            else:
                inputs = {
                    "user_input": row["question"],
                    "response": row["answer"],
                    "retrieved_contexts": row["contexts"],
                }
                faith_score = faithfulness.score(**inputs).value
                relevancy_score = answer_relevancy.score(
                    user_input=row["question"],
                    response=row["answer"],
                ).value
            scored_rows.append(
                {
                    "faithfulness": float(faith_score),
                    "answer_relevancy": float(relevancy_score),
                }
            )

        count = max(1, len(scored_rows))
        quality = {
            metric: sum(row[metric] for row in scored_rows) / count
            for metric in ("faithfulness", "answer_relevancy")
        }
        configuration["answer_quality"] = quality
        for report_row, scores in zip(configuration["per_question"], scored_rows):
            report_row.update(scores)


def evaluate_day20(
    index_dir=RAG_INDEX_DIR,
    dataset_path=RAG_EVAL_DATASET,
    output_path=DAY20_EVALUATION_PATH,
    top_k=RAG_TOP_K,
    candidate_k=RAG_CANDIDATE_K,
    knowledge_base=None,
    llm=None,
    reranker=None,
    run_ragas=True,
):
    """Compare the Day 19 dense baseline with Day 20 hybrid + re-ranking."""
    dataset = load_evaluation_dataset(dataset_path)
    knowledge_base = knowledge_base or load_knowledge_base(directory=index_dir)

    if run_ragas:
        try:
            from ragas.embeddings import HuggingFaceEmbeddings  # noqa: F401
            from ragas.llms import LangchainLLMWrapper  # noqa: F401
            from ragas.metrics.collections import (
                AnswerRelevancy,  # noqa: F401
                Faithfulness,  # noqa: F401
            )
        except ImportError as exc:
            raise RuntimeError(
                "RAGAS is required for answer-quality scores. Install it with `pip install -r requirements.txt`."
            ) from exc
        if llm is None:
            from ..assistant.client import LLMClient

            llm = LLMClient()
        if reranker is None:
            reranker = CrossEncoderReranker(RAG_RERANKER_MODEL)

    configurations = [
        _run_configuration(
            knowledge_base,
            dataset,
            name="day19_vector_baseline",
            retrieval_mode="vector",
            rerank=False,
            top_k=top_k,
            candidate_k=candidate_k,
            reranker=None,
            llm=llm,
        ),
        _run_configuration(
            knowledge_base,
            dataset,
            name="day20_hybrid_reranked",
            retrieval_mode="hybrid",
            rerank=True,
            top_k=top_k,
            candidate_k=candidate_k,
            reranker=reranker,
            llm=llm,
        ),
    ]

    if run_ragas:
        _score_with_ragas(configurations, knowledge_base, llm)

    retrieval_metric_names = [f"recall_at_{top_k}", f"mrr_at_{top_k}"]
    for configuration in configurations:
        retrieval_values = [
            configuration["retrieval_metrics"][metric]
            for metric in retrieval_metric_names
        ]
        quality_values = list((configuration["answer_quality"] or {}).values())
        configuration["selection_score"] = sum(retrieval_values + quality_values) / len(
            retrieval_values + quality_values
        )
        configuration.pop("_rows", None)

    winner = max(configurations, key=lambda item: item["selection_score"])
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_path": str(dataset_path),
        "dataset_size": len(dataset),
        "evaluation": "RAGAS faithfulness + answer relevancy"
        if run_ragas
        else "retrieval-only (Recall@k + MRR@k)",
        "configurations": configurations,
        "selection": {
            "name": winner["name"],
            "retrieval_mode": winner["retrieval_mode"],
            "rerank": winner["rerank"],
            "top_k": top_k,
            "candidate_k": candidate_k,
            "score": winner["selection_score"],
            "rule": "Mean of Recall@k, MRR@k, and, when enabled, RAGAS faithfulness and answer relevancy.",
        },
    }

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
        report["output_path"] = str(path)
    return report
