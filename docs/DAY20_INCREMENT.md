# Day 20 increment: hybrid retrieval, re-ranking and evaluation

## What was added

- `src/rag/retrieval.py`: TF-IDF keyword search, reciprocal-rank fusion (RRF) for TF-IDF + FAISS candidates, and a lazy sentence-transformers `CrossEncoder` re-ranker.
- `src/rag/grounded.py`: optional retrieval strategy and re-ranking settings on the grounded assistant. The existing vector-only route remains available as the Day 19 baseline.
- `src/rag/evaluation.py`: a repeatable comparison of vector-only retrieval with hybrid + cross-encoder retrieval. It reports Recall@k and MRR@k, and can add RAGAS Faithfulness and AnswerRelevancy scores for generated answers.
- `data/rag_evaluation.json`: six fixed product and policy questions, reference answers and relevant document IDs.
- `src/assistant/service.py`: hybrid retrieval and re-ranking are the assistant defaults; `--retrieval vector --no-rerank` selects the Day 19 baseline.
- `src/rag/service.py`: search flags for the two retrieval modes and an `evaluate` command.

## How it connects to earlier days

- Day 18 still owns corpus construction, embeddings and the persisted FAISS index.
- Day 19's vector-only retrieval and grounded answer prompt are preserved as the comparison baseline.
- Day 20 runs TF-IDF over the exact same stored chunks as the vector index, merges ranked results with RRF, then applies a cross-encoder only to the short candidate list.

## The three teaching sessions

1. **Hybrid retrieval.** Retrieve once by dense vector similarity and once by TF-IDF keyword relevance; combine ranks with reciprocal-rank fusion so score scales do not need to match.
2. **Re-ranking.** Score the fused candidates as `(question, passage)` pairs with `cross-encoder/ms-marco-MiniLM-L6-v2`, then send only the best `top_k` passages to the grounded assistant.
3. **Evaluation.** Compare the Day 19 and Day 20 configurations on the same six questions. Recall@k and MRR@k measure whether the labeled source document was found and how high it ranked. RAGAS Faithfulness checks support from retrieved context; AnswerRelevancy checks alignment with the question.

## Defaults

- Final prompt context: 4 chunks (`RAG_TOP_K`).
- Hybrid candidate pool: up to 20 chunks (`RAG_CANDIDATE_K`), bounded by the index size.
- Fusion: equal vector/keyword weights and RRF constant 60.
- Re-ranker: `cross-encoder/ms-marco-MiniLM-L6-v2`.
- Assistant serving: hybrid + re-ranking by default. The Day 19 baseline remains selectable from the assistant CLI.

## Run it

```bash
python -m src.rag build
python -m src.rag search "How much does express delivery cost?" --mode hybrid --rerank
python -m src.rag evaluate
```

`python -m src.rag evaluate` creates `reports/day20_evaluation.json`. It generates answers for both configurations, then asks RAGAS to score faithfulness and answer relevancy. This uses the configured Gemini API key and sends the benchmark questions, generated answers and retrieved product/policy passages to that model for evaluation. Use `python -m src.rag evaluate --retrieval-only` to measure retrieval locally without answer generation or RAGAS; it still loads the sentence-transformer embeddings and cross-encoder, downloading their weights if they are not cached.

The report selects the higher-scoring configuration using the mean of Recall@k, MRR@k and, in a full evaluation, Faithfulness and AnswerRelevancy. It records the selection alongside per-question ranks and scores for review.

## Interpretation and limits

- The six questions are a small, curated smoke benchmark, not a statistically representative support workload.
- TF-IDF scores and vector similarity scores are retained for inspection; RRF combines ranks rather than treating these differently scaled scores as interchangeable.
- A cross-encoder improves candidate ordering only when a relevant chunk is present in the candidate pool.
- RAGAS values depend on the configured evaluator model. Re-run with the same model and dataset when comparing changes.
- A retrieval-only run was recorded in `reports/day20_evaluation.json`: both configurations reached Recall@4 `1.000` and MRR@4 `1.000`. RAGAS answer scores still need a valid Gemini key and a full evaluation run.
