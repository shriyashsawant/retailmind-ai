# Day 22 increment: multi-agent orchestration

## What was added

- `src/assistant/orchestrator.py`: `RetailMindOrchestrator` builds a LangGraph workflow with a supervisor and three specialist nodes: grounded support, order lookup, and inventory lookup.
- The supervisor plans one or more specialist hand-offs for the current request, checks that obvious intents are covered, and combines the specialist evidence into a single response.
- Graph state carries the original question, recent conversation context, planned tasks, the current hand-off index, raw specialist results, and source records. Specialists return their result to the supervisor before the next task runs.
- The support specialist reuses the Day 19/20 grounded RAG chatbot and returns its source citations. Order and inventory specialists reuse the Day 21 Online Retail data lookups.
- `src/assistant/service.py`: the existing `ask` and `chat` commands now use the Day 22 workflow through `get_agent`; the Day 21 `RetailMindAgent` remains available as a standalone implementation.
- `README.md`: documents the new workflow and marks Increment 22 complete.

## Workflow

```mermaid
flowchart TD
    A[User request] --> B[Supervisor plans tasks]
    B -->|policy or product question| C[Grounded support agent]
    B -->|order or invoice question| D[Order agent]
    B -->|stock or movement question| E[Inventory agent]
    C --> F[Shared graph state]
    D --> F
    E --> F
    F --> B
    B -->|all tasks complete| G[Supervisor combines evidence]
    G --> H[Answer with support sources]
```

## Run

```bash
python -m src.assistant ask "Check invoice 536365 and explain the return policy" --show-sources
python -m src.assistant ask "How many units moved for stock code 85123A?"
python -m src.assistant chat
```

The configured `GOOGLE_API_KEY` or `GEMINI_API_KEY` is needed for supervisor planning and response composition. Support questions also need the Day 18 FAISS index and its embedding model. The Online Retail sample only covers the rows included in `data/raw/online_retail_sample.csv`; replace it with the full dataset for broader lookup coverage.

## Scope note

The order specialist reports the status derived by the Day 21 sample-data lookup (including the project's cancellation convention). The sample is a historical transaction dataset, not a live order-management system, so it cannot confirm current shipment or fulfillment status.

## Business value

One support request can now combine a policy answer with an order or product lookup. This reduces manual hand-offs and keeps the evidence together for one response; grounded support results retain citations for review.

## Open blockers

- Live supervisor planning and response composition need `GOOGLE_API_KEY` or `GEMINI_API_KEY`.
- Support routing needs the local RAG index and embedding model to be available.
- The bundled Online Retail sample is limited and historical; live order tracking and inventory writes are outside this increment.
- End-to-end runtime execution could not be verified in the local shell because `langchain` is not installed there. Python syntax compilation passed; no test suite was run.
