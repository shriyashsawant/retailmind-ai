# Day 18 increment: RAG foundations — vector knowledge base

## What was added
- `src/rag/corpus.py`: collects RetailMind knowledge into one corpus. It loads checked-in product catalog entries, store policies, and brand voice from `data/raw/product_catalog.json`, and optionally loads Kaggle `styles.csv` product metadata when `data/fashion_product_images/styles.csv` is present.
- `src/rag/chunking.py`: splits documents into overlapping chunks with LangChain `RecursiveCharacterTextSplitter`. Each chunk keeps source metadata so retrieval results can be traced back to a product or policy.
- `src/rag/index.py`: embeds chunks with `sentence-transformers/all-MiniLM-L6-v2`, normalizes vectors, stores them in a FAISS `IndexFlatIP`, and persists `index.faiss`, `chunks.jsonl`, and `meta.json`.
- `src/rag/service.py` plus `src/rag/__main__.py`: public API and CLI for `python -m src.rag build` and `python -m src.rag search "..."`.
- `src/config.py`: Day 18 paths and defaults for embedding model, chunk size, overlap, top-k, and index directory.
- `requirements.txt` and `.gitignore`: Day 18 RAG dependencies and ignored persisted index directory.
- `tests/test_day18.py`: 9 offline tests covering corpus loading, chunking/overlap, FAISS build/search/persist round-trip, service behavior, and CLI build with a fake embedder.

## How it connects to earlier days
- Day 14 created the assistant and catalog/policy knowledge. Day 18 turns that same knowledge into a searchable semantic index.
- Day 17 added CLIP multimodal product search. Day 18 adds text knowledge retrieval over policies, FAQs, and product metadata, which is the foundation for grounded RAG answers.
- The module follows the same `src/*/service.py` + CLI pattern used by earlier RetailMind increments.

## The three teaching sessions
1. **Corpus collection.** Gather product metadata and policy/FAQ docs into one clean document set, with source metadata attached.
2. **Chunking and embeddings.** Split long text into coherent overlapping chunks, then embed each chunk into a numeric vector with sentence-transformers.
3. **Vector DB and semantic search.** Store vectors in FAISS, run top-k similarity search, inspect relevance, and persist the index for the next RAG day.

## What happened in this increment
1. Built a corpus loader that works even when Kaggle `styles.csv` is absent.
2. Added chunking with size/overlap defaults (`350` chars, `60` overlap).
3. Added FAISS index build/save/load and semantic search API.
4. Added CLI commands for building and querying the knowledge base.
5. Added offline tests with deterministic fake embeddings so verification does not download models.

## Results
The checked-in catalog currently yields a small knowledge base (products + policies + brand voice). With the fake embedder in tests, semantic queries return relevant policy/product chunks and the FAISS index round-trips through save/load.

Example commands:

```bash
python -m src.rag build
python -m src.rag search "How do I return an unused item?"
python -m src.rag search "Which headphones have long battery life?"
```

If you add Kaggle `data/fashion_product_images/styles.csv`, rebuild the index to include those product metadata rows:

```bash
python -m src.rag build --styles data/fashion_product_images/styles.csv
```

## Business value
Semantic search lets RetailMind retrieve relevant product facts and policy passages before generating an answer. This reduces hallucinations, makes answers auditable to a source chunk, and creates the retrieval layer needed for the next RAG assistant increment.

## Open blockers / honest notes
1. **Kaggle styles.csv is not bundled.** The corpus builder supports it, but this session only indexed the checked-in catalog/policy docs.
2. **Real embedding model not downloaded here.** The first real `build`/`search` will download `sentence-transformers/all-MiniLM-L6-v2` unless cached.
3. **FAISS index is local and gitignored.** `reports/rag_index/` is generated output; rebuild it after clone or corpus changes.
4. **Chunking is heuristic.** The defaults are sensible for short docs, but larger policy PDFs/FAQ pages may need tuning.
5. **Next iteration:** build the RAG assistant that retrieves these chunks and generates grounded answers with citations.
