# Day 21 increment: AI agents — tool use

## What was added
- `src/assistant/tools.py`: order-status and inventory lookup tools over Online Retail data (`data/raw/online_retail_sample.csv` by default). Tools have clear descriptions and return graceful "not found" messages when nothing matches.
- `src/assistant/agent.py`: `RetailMindAgent` uses LangChain `create_agent` with function-calling tools: `check_order_status`, `check_inventory`, and `search_knowledge_base` (grounded RAG). It handles multi-tool questions and keeps short conversation history.
- `src/assistant/service.py` / CLI: `ask` and `chat` now run the Day 21 agent; added `--retail-data` for the Online Retail CSV. Grounded RAG remains available through the agent's knowledge-base tool.
- `data/raw/online_retail_sample.csv`: small sample Online Retail rows for local testing.
- `tests/test_day21.py`: offline tests for tool lookups, missing-data handling, tool text output, agent history/answers, and CLI wiring.

## How it connects to earlier days
- Day 18/19/20 provide the grounded knowledge base; Day 21 connects that RAG capability as a tool so the agent can both answer and act.
- Day 14 assistant CLI surface is preserved, but now backed by an action-taking agent.

## What happened in this iteration
1. Exposed Online Retail order/inventory lookups as callable LangChain tools with clear descriptions.
2. Added function-calling agent that fills tool arguments from user questions.
3. Tested multi-tool and missing-result behavior with offline tests.
4. Connected agent to grounded RAG through `search_knowledge_base` tool.

## Run
```bash
python -m src.assistant ask "What is the status of invoice 536365?"
python -m src.assistant ask "How many units moved for stock code 85123A?"
python -m src.assistant ask "Check invoice 536365 and also what is the return policy?" --show-sources
python -m src.assistant chat
```

## Open blockers / honest notes
- Real LLM responses need `GOOGLE_API_KEY`/`GEMINI_API_KEY` in `.env`; tests use injected fake agents.
- `data/raw/online_retail_sample.csv` is a small sample; replace with full Online Retail II CSV for real coverage.
- Tool selection quality depends on the live Gemini model and prompt; offline tests validate tool behavior and wiring, not live model reasoning.
