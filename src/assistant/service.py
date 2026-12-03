import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from ..config import (
    CATALOG_PATH,
    CLIP_INDEX_PATH,
    DAY20_EVALUATION_PATH,
    DAY23_LORA_ADAPTER_DIR,
    DAY23_LORA_DATA_PATH,
    DAY23_LORA_EPOCHS,
    DAY23_LORA_MAX_LENGTH,
    DAY23_LORA_MODEL,
    DAY23_LORA_REPORT_PATH,
    RAG_CANDIDATE_K,
    RAG_INDEX_DIR,
    RAG_RETRIEVAL_MODE,
    RAG_RERANK_ENABLED,
    RAG_RERANKER_MODEL,
    RAG_TOP_K,
    REVIEW_DATA_PATH,
    SEARCH_RESULT_LIMIT,
    SUMMARIES_PATH,
)
from .client import LLMConfigurationError, LLMError
from .orchestrator import RetailMindOrchestrator
from .rag_chatbot import GroundedSupportChatbot
from .summarizer import ReviewSummarizer, summarize_reviews
from .tts import synthesize_support_reply


def build_summaries(
    product_id=None,
    output_path=SUMMARIES_PATH,
    reviews_path=REVIEW_DATA_PATH,
    catalog_path=CATALOG_PATH,
    summarizer=None,
):
    """Generate review theme summaries and persist them as JSON."""
    summaries = summarize_reviews(
        product_id=product_id,
        reviews_path=reviews_path,
        catalog_path=catalog_path,
        summarizer=summarizer,
    )
    artifact = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "amazon_polarity-style review sample",
        "summaries": summaries,
    }

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(artifact, handle, indent=2)
    return artifact


_CHATBOT = None
_AGENT = None


def _locked_retrieval_settings():
    """Use the latest Day 20 selection report when it is available."""
    retrieval_mode = RAG_RETRIEVAL_MODE
    rerank = RAG_RERANK_ENABLED
    top_k = RAG_TOP_K
    candidate_k = RAG_CANDIDATE_K
    try:
        with open(DAY20_EVALUATION_PATH, "r", encoding="utf-8") as handle:
            selection = json.load(handle).get("selection", {})
        selected_mode = selection.get("retrieval_mode")
        selected_rerank = selection.get("rerank")
        if selected_mode in {"vector", "hybrid"} and isinstance(selected_rerank, bool):
            retrieval_mode = selected_mode
            rerank = selected_rerank
            top_k = max(1, int(selection.get("top_k", top_k)))
            candidate_k = max(top_k, int(selection.get("candidate_k", candidate_k)))
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return retrieval_mode, rerank, top_k, candidate_k


def get_chatbot(
    catalog_path=CATALOG_PATH,
    index_dir=RAG_INDEX_DIR,
    top_k=None,
    retrieval_mode=None,
    rerank=None,
    candidate_k=None,
    llm=None,
):
    """Return the shared grounded support bot so a CLI session keeps history."""
    global _CHATBOT
    locked_mode, locked_rerank, locked_top_k, locked_candidate_k = _locked_retrieval_settings()
    retrieval_mode = retrieval_mode or locked_mode
    rerank = locked_rerank if rerank is None else rerank
    top_k = locked_top_k if top_k is None else top_k
    candidate_k = locked_candidate_k if candidate_k is None else candidate_k
    cache_key = (
        str(catalog_path),
        str(index_dir),
        int(top_k),
        retrieval_mode,
        bool(rerank),
        int(candidate_k),
        id(llm) if llm is not None else None,
    )
    current_key = getattr(_CHATBOT, "_cache_key", None)
    if _CHATBOT is None or current_key != cache_key:
        chatbot_options = {
            "catalog_path": catalog_path,
            "index_dir": index_dir,
            "top_k": top_k,
            "retrieval_mode": retrieval_mode,
            "rerank": rerank,
            "candidate_k": candidate_k,
            "reranker_model": RAG_RERANKER_MODEL,
        }
        if llm is not None:
            chatbot_options["llm"] = llm
        _CHATBOT = GroundedSupportChatbot(**chatbot_options)
        _CHATBOT._cache_key = cache_key
    return _CHATBOT


def get_agent(index_dir=RAG_INDEX_DIR, top_k=None, retail_data_path=None):
    """Return the shared Day 22 supervisor workflow."""
    global _AGENT
    from ..config import ONLINE_RETAIL_FILE

    _, _, locked_top_k, _ = _locked_retrieval_settings()
    top_k = locked_top_k if top_k is None else top_k
    retail_data_path = str(retail_data_path or ONLINE_RETAIL_FILE)
    cache_key = (str(index_dir), int(top_k), retail_data_path)
    if _AGENT is None or getattr(_AGENT, "_cache_key", None) != cache_key:
        _AGENT = RetailMindOrchestrator(
            index_dir=index_dir,
            top_k=top_k,
            retail_data_path=retail_data_path,
        )
        _AGENT._cache_key = cache_key
    return _AGENT


def answer(question, product_id=None, chatbot=None, include_sources=False):
    """Ask the shared Day 22 support workflow one question."""
    bot = chatbot or get_agent()
    if hasattr(bot, "ask"):
        try:
            return bot.ask(question, product_id=product_id, include_sources=include_sources)
        except TypeError:
            result = bot.ask(question)
            if include_sources:
                return result
            return result.get("answer", result) if isinstance(result, dict) else result
    raise TypeError("chatbot must provide ask()")


def speak(
    question,
    product_id=None,
    chatbot=None,
    synthesizer=None,
    output_path=None,
    dry_run=False,
):
    """Answer a support question and optionally speak the reply aloud."""
    reply = answer(question, product_id=product_id, chatbot=chatbot)
    if isinstance(reply, dict):
        reply = reply.get("answer", "")
    artifact = {
        "question": question,
        "product_id": product_id,
        "text": reply,
        "dry_run": dry_run,
    }
    if dry_run:
        artifact["output"] = None
        return artifact

    spoken = synthesize_support_reply(
        reply, output_path=output_path, synthesizer=synthesizer
    )
    artifact.update(spoken)
    artifact["question"] = question
    artifact["product_id"] = product_id
    return artifact


def search_catalog(
    query_text=None,
    query_image=None,
    index_path=CLIP_INDEX_PATH,
    limit=SEARCH_RESULT_LIMIT,
    build=False,
):
    """Search the catalog with CLIP text and/or image queries."""
    from ..multimodal.service import search as catalog_search

    return catalog_search(
        query_text=query_text,
        query_image=query_image,
        index_path=index_path,
        limit=limit,
        build=build,
    )


def main(argv=None):
    locked_mode, locked_rerank, locked_top_k, locked_candidate_k = _locked_retrieval_settings()
    parser = argparse.ArgumentParser(description="RetailMind LLM assistant")
    subparsers = parser.add_subparsers(dest="command", required=True)

    summary_parser = subparsers.add_parser("summaries", help="Summarize reviews by product")
    summary_parser.add_argument("--product", help="Limit to one product_id")
    summary_parser.add_argument("--output", default=str(SUMMARIES_PATH))
    summary_parser.add_argument("--model", help="Hugging Face summarization model")

    lora_build_parser = subparsers.add_parser(
        "lora-build", help="Build deterministic RetailMind LoRA training examples"
    )
    lora_build_parser.add_argument("--catalog", default=str(CATALOG_PATH))
    lora_build_parser.add_argument("--output", default=str(DAY23_LORA_DATA_PATH))

    lora_train_parser = subparsers.add_parser(
        "lora-train", help="Train and evaluate a local LoRA support adapter"
    )
    lora_train_parser.add_argument("--catalog", default=str(CATALOG_PATH))
    lora_train_parser.add_argument("--data", default=str(DAY23_LORA_DATA_PATH))
    lora_train_parser.add_argument("--model", default=DAY23_LORA_MODEL)
    lora_train_parser.add_argument("--adapter-dir", default=str(DAY23_LORA_ADAPTER_DIR))
    lora_train_parser.add_argument("--report", default=str(DAY23_LORA_REPORT_PATH))
    lora_train_parser.add_argument("--epochs", type=int, default=DAY23_LORA_EPOCHS)
    lora_train_parser.add_argument("--batch-size", type=int, default=2)
    lora_train_parser.add_argument("--max-length", type=int, default=DAY23_LORA_MAX_LENGTH)

    lora_ask_parser = subparsers.add_parser(
        "lora-ask", help="Ask the grounded support bot using the trained local LoRA adapter"
    )
    lora_ask_parser.add_argument("question")
    lora_ask_parser.add_argument("--index-dir", default=str(RAG_INDEX_DIR))
    lora_ask_parser.add_argument("--top-k", type=int, default=locked_top_k)
    lora_ask_parser.add_argument(
        "--retrieval", choices=("hybrid", "vector"), default=locked_mode
    )
    lora_ask_parser.add_argument("--candidate-k", type=int, default=locked_candidate_k)
    lora_ask_parser.add_argument(
        "--rerank", action=argparse.BooleanOptionalAction, default=locked_rerank
    )
    lora_ask_parser.add_argument("--model", default=DAY23_LORA_MODEL)
    lora_ask_parser.add_argument("--adapter-dir", default=str(DAY23_LORA_ADAPTER_DIR))
    lora_ask_parser.add_argument("--show-sources", action="store_true")

    ask_parser = subparsers.add_parser("ask", help="Ask the supervisor workflow (specialists + RAG)")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--product", help="Optional product hint for compatibility")
    ask_parser.add_argument("--index-dir", default=str(RAG_INDEX_DIR))
    ask_parser.add_argument("--top-k", type=int, default=locked_top_k)
    ask_parser.add_argument("--retail-data", default=None, help="Online Retail CSV for order/inventory tools")
    ask_parser.add_argument("--retrieval", choices=("hybrid", "vector"), default=locked_mode)
    ask_parser.add_argument("--candidate-k", type=int, default=locked_candidate_k)
    ask_parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=locked_rerank)
    ask_parser.add_argument("--show-sources", action="store_true")

    chat_parser = subparsers.add_parser("chat", help="Start an interactive supervisor workflow chat")
    chat_parser.add_argument("--product", help="Optional product hint for compatibility")
    chat_parser.add_argument("--index-dir", default=str(RAG_INDEX_DIR))
    chat_parser.add_argument("--top-k", type=int, default=locked_top_k)
    chat_parser.add_argument("--retail-data", default=None, help="Online Retail CSV for order/inventory tools")
    chat_parser.add_argument("--retrieval", choices=("hybrid", "vector"), default=locked_mode)
    chat_parser.add_argument("--candidate-k", type=int, default=locked_candidate_k)
    chat_parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=locked_rerank)
    chat_parser.add_argument("--show-sources", action="store_true")

    speak_parser = subparsers.add_parser("speak", help="Speak a support answer aloud")
    speak_parser.add_argument("question")
    speak_parser.add_argument("--product", help="Ground the answer in one product")
    speak_parser.add_argument("--output", help="Write the WAV to this path")
    speak_parser.add_argument(
        "--dry-run", action="store_true", help="Print the reply without loading TTS"
    )

    search_parser = subparsers.add_parser("search", help="CLIP catalog search")
    search_parser.add_argument("query", nargs="?")
    search_parser.add_argument("--image", help="Search with this product image")
    search_parser.add_argument("--index", default=str(CLIP_INDEX_PATH))
    search_parser.add_argument("--limit", type=int, default=SEARCH_RESULT_LIMIT)
    search_parser.add_argument("--build", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "lora-build":
        from .lora import build_lora_dataset

        try:
            result = build_lora_dataset(catalog_path=args.catalog, output_path=args.output)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"Could not build LoRA training data: {exc}")
            return 1
        print(
            f"Wrote {result['example_count']} examples from {result['source_count']} sources "
            f"to {result['output_path']}"
        )
        print(f"Counts by kind: {result['counts_by_kind']}")
        return 0

    if args.command == "lora-train":
        from .lora import train_lora

        try:
            report = train_lora(
                catalog_path=args.catalog,
                data_path=args.data,
                adapter_dir=args.adapter_dir,
                report_path=args.report,
                model_name=args.model,
                epochs=args.epochs,
                batch_size=args.batch_size,
                max_length=args.max_length,
            )
        except (RuntimeError, ValueError, OSError, FileNotFoundError) as exc:
            print(f"Could not train the LoRA adapter: {exc}")
            return 1
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "lora-ask":
        from .lora import LoRAChatModel

        try:
            local_model = LoRAChatModel(
                model_name=args.model,
                adapter_dir=args.adapter_dir,
            )
            chatbot = get_chatbot(
                index_dir=args.index_dir,
                top_k=args.top_k,
                retrieval_mode=args.retrieval,
                rerank=args.rerank,
                candidate_k=args.candidate_k,
                llm=local_model,
            )
            result = chatbot.ask(args.question, include_sources=args.show_sources)
        except (
            LLMError,
            LLMConfigurationError,
            RuntimeError,
            ValueError,
            FileNotFoundError,
            OSError,
        ) as exc:
            print(f"Could not answer with the local LoRA model: {exc}")
            return 1
        if args.show_sources and isinstance(result, dict):
            print(result.get("answer", ""))
            sources = result.get("sources", [])
            if sources:
                print("\nSources:")
                for source in sources:
                    print(
                        f"- [{source.get('rank')}] {source.get('title')} "
                        f"({source.get('doc_id')}) score={source.get('score', 0):.4f}"
                    )
        else:
            print(result["answer"] if isinstance(result, dict) else result)
        return 0

    if args.command == "summaries":
        summarizer = ReviewSummarizer(model_name=args.model) if args.model else None
        try:
            artifact = build_summaries(
                product_id=args.product,
                output_path=args.output,
                summarizer=summarizer,
            )
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"Could not build summaries: {exc}")
            return 1

        for summary in artifact["summaries"]:
            print(f"\n{summary['product_name']} ({summary['product_id']})")
            for theme in summary["themes"]:
                print(f"  {theme['theme']} ({theme['review_count']} reviews)")
                print(f"    {theme['summary']}")
        print(f"\nSaved summaries -> {args.output}")
        return 0

    if args.command == "search":
        if not args.query and not args.image:
            parser.error("search needs a text query, --image, or both")
        try:
            result = search_catalog(
                query_text=args.query,
                query_image=args.image,
                index_path=args.index,
                limit=args.limit,
                build=args.build,
            )
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"Could not search the catalog: {exc}")
            return 1
        print(f"mode: {result['mode']}")
        for item in result["results"]:
            print(
                f"{item['rank']}. {item['product_id']} {item['name']} "
                f"| score {item['score']:.4f} | {item['image_source']}"
            )
        return 0

    if args.command == "speak":
        try:
            artifact = speak(
                args.question,
                product_id=args.product,
                output_path=args.output,
                dry_run=args.dry_run,
            )
        except (LLMError, LLMConfigurationError, RuntimeError, ValueError, OSError) as exc:
            print(f"Could not speak reply: {exc}")
            return 1
        print(artifact["text"])
        if artifact.get("output"):
            print(f"Saved voice -> {artifact['output']}")
        else:
            print("Dry run only: no audio file was written.")
        return 0

    try:
        chatbot = get_agent(
            index_dir=getattr(args, "index_dir", RAG_INDEX_DIR),
            top_k=getattr(args, "top_k", locked_top_k),
            retail_data_path=getattr(args, "retail_data", None),
        )
        # Preserve Day 20 retrieval flags by configuring agent RAG tool when present.
        if hasattr(chatbot, "rag_chatbot"):
            try:
                chatbot.rag_chatbot = get_chatbot(
                    index_dir=getattr(args, "index_dir", RAG_INDEX_DIR),
                    top_k=getattr(args, "top_k", locked_top_k),
                    retrieval_mode=getattr(args, "retrieval", locked_mode),
                    rerank=getattr(args, "rerank", locked_rerank),
                    candidate_k=getattr(args, "candidate_k", locked_candidate_k),
                )
            except Exception:
                pass
    except Exception as exc:
        try:
            chatbot = get_chatbot(
                index_dir=getattr(args, "index_dir", RAG_INDEX_DIR),
                top_k=getattr(args, "top_k", locked_top_k),
                retrieval_mode=getattr(args, "retrieval", locked_mode),
                rerank=getattr(args, "rerank", locked_rerank),
                candidate_k=getattr(args, "candidate_k", locked_candidate_k),
            )
        except Exception:
            print(f"Could not start the agent: {exc}")
            return 1

    if args.command == "ask":
        try:
            try:
                result = chatbot.ask(
                    args.question,
                    product_id=getattr(args, "product", None),
                    include_sources=args.show_sources,
                )
            except TypeError:
                result = chatbot.ask(args.question, include_sources=args.show_sources)
        except (LLMError, LLMConfigurationError, ValueError, FileNotFoundError) as exc:
            print(f"Could not answer: {exc}")
            return 1
        if args.show_sources and isinstance(result, dict):
            print(result.get("answer", ""))
            sources = result.get("sources", [])
            if sources:
                print("\nSources:")
                for source in sources:
                    print(
                        f"- [{source.get('rank')}] {source.get('title')} "
                        f"({source.get('doc_id')}) score={source.get('score', 0):.4f}"
                    )
        else:
            print(result["answer"] if isinstance(result, dict) else result)
        return 0

    print("RetailMind agent chat. Type 'quit' or 'exit' to leave.")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        try:
            result = chatbot.ask(question, include_sources=args.show_sources)
            text_out = result["answer"] if isinstance(result, dict) else result
            print(f"\nAssistant: {text_out}\n")
        except (LLMError, LLMConfigurationError, ValueError, FileNotFoundError) as exc:
            print(f"Error: {exc}")
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
