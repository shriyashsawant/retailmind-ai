# Day 19 increment: RAG pipeline — grounded Q&A

## What was added
- `src/rag/grounded.py`: retrieval-grounded RAG assistant over the Day 18 FAISS store. It formats retrieved chunks as context, uses a LangChain prompt that requires context-only answers and source labels, and returns answer + supporting sources.
- `src/assistant/rag_chatbot.py`: compatibility wrapper exposing the grounded assistant through the existing assistant chatbot shape (`ask`, `reset`, `conversation_history`).
- `src/assistant/service.py` / CLI: `ask` and `chat` now use the grounded RAG assistant. Added `--index-dir`, `--top-k`, and `--show-sources` for inspectable, verifiable answers.
- `src/assistant/chatbot.py`: kept as legacy Day 14 token-overlap chatbot for comparison; no longer the default production path.
- `tests/test_day19.py`: 5 offline tests with fake embeddings and a recording LLM covering context formatting, grounded answer+sources, missing-context behavior, chatbot compatibility, and CLI `--show-sources`.

## How it connects to earlier days
- Day 18 built the FAISS knowledge base and semantic search. Day 19 consumes that store as the retrieval layer.
- Day 14 created the assistant interface; Day 19 replaces its ungrounded behavior with retrieval-grounded answers while preserving the CLI/service entry points.
- Day 17 voice/search features remain available; `speak` now speaks grounded RAG answers.

## The three teaching sessions
1. **RAG chain.** Retrieve relevant chunks from the Day 18 vector store and pass them into an LLM prompt.
2. **Grounded prompting.** Instruct the model to answer only from retrieved context and cite source labels; return supporting passages for verification.
3. **Hallucination checks.** Test real customer/staff questions and missing-context questions. When evidence is absent, the assistant should clearly refuse to guess.

## What happened in this increment
1. Wired retrieval from `src/rag.index.load_knowledge_base` into a grounded QA flow.
2. Added a strict context-only prompt with citation requirement and missing-context fallback.
3. Returned structured results with answer, sources, scores, and retrieved context.
4. Replaced the Day 14 ungrounded `ask/chat` path with the grounded RAG assistant.
5. Added offline tests for grounding behavior and source visibility.

## Results
Offline tests pass with fake retrieval and recording LLMs. In real use, build the Day 18 index first, then ask questions:

```bash
python -m src.rag build
python -m src.assistant ask "How do I return an unused item?" --show-sources
python -m src.assistant ask "Which headphones have long battery life?" --show-sources
python -m src.assistant ask "Do you sell spaceships?" --show-sources
```

The last question should produce a missing-information response rather than a hallucinated product.

## Business value
Grounded answers reduce hallucination risk in customer support and internal staff workflows. Source-backed responses are easier to trust, audit, and debug, which is essential before exposing the assistant to real users.

## Open blockers / honest notes
1. **Real LLM key/config required for live answers.** Offline tests use a recording LLM; real `ask/chat` needs `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) with the configured Gemini model.
2. **Retrieval quality is only as good as Day 18 index/chunks.** Poor chunking or missing docs can cause missing-context answers.
3. **Citations are prompt-guided.** The model is instructed to cite labels; future work can enforce structured citation schemas.
4. **Day 20 follow-up.** Hybrid retrieval, cross-encoder re-ranking, and measured evaluation are implemented in `docs/DAY20_INCREMENT.md`.
