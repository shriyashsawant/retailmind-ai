import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from ..config import (
    CATALOG_PATH,
    CLIP_INDEX_PATH,
    RAG_INDEX_DIR,
    RAG_TOP_K,
    REVIEW_DATA_PATH,
    SEARCH_RESULT_LIMIT,
    SUMMARIES_PATH,
)
from .client import LLMConfigurationError, LLMError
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


def get_chatbot(catalog_path=CATALOG_PATH, index_dir=RAG_INDEX_DIR, top_k=RAG_TOP_K):
    """Return the shared grounded support bot so a CLI session keeps history."""
    global _CHATBOT
    cache_key = (str(catalog_path), str(index_dir), int(top_k))
    current_key = getattr(_CHATBOT, "_cache_key", None)
    if _CHATBOT is None or current_key != cache_key:
        _CHATBOT = GroundedSupportChatbot(
            catalog_path=catalog_path, index_dir=index_dir, top_k=top_k
        )
        _CHATBOT._cache_key = cache_key
    return _CHATBOT


def answer(question, product_id=None, chatbot=None, include_sources=False):
    """Ask the grounded support assistant one question."""
    bot = chatbot or get_chatbot()
    return bot.ask(question, product_id=product_id, include_sources=include_sources)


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
    parser = argparse.ArgumentParser(description="RetailMind LLM assistant")
    subparsers = parser.add_subparsers(dest="command", required=True)

    summary_parser = subparsers.add_parser("summaries", help="Summarize reviews by product")
    summary_parser.add_argument("--product", help="Limit to one product_id")
    summary_parser.add_argument("--output", default=str(SUMMARIES_PATH))
    summary_parser.add_argument("--model", help="Hugging Face summarization model")

    ask_parser = subparsers.add_parser("ask", help="Ask one grounded support question")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--product", help="Optional product hint for compatibility")
    ask_parser.add_argument("--index-dir", default=str(RAG_INDEX_DIR))
    ask_parser.add_argument("--top-k", type=int, default=RAG_TOP_K)
    ask_parser.add_argument("--show-sources", action="store_true")

    chat_parser = subparsers.add_parser("chat", help="Start an interactive grounded support chat")
    chat_parser.add_argument("--product", help="Optional product hint for compatibility")
    chat_parser.add_argument("--index-dir", default=str(RAG_INDEX_DIR))
    chat_parser.add_argument("--top-k", type=int, default=RAG_TOP_K)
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
        chatbot = get_chatbot(index_dir=getattr(args, "index_dir", RAG_INDEX_DIR), top_k=getattr(args, "top_k", RAG_TOP_K))
    except (LLMConfigurationError, OSError, FileNotFoundError, ValueError) as exc:
        print(f"Could not start the support bot: {exc}")
        return 1

    if args.command == "ask":
        try:
            try:
                result = chatbot.ask(
                    args.question,
                    product_id=args.product,
                    include_sources=args.show_sources,
                )
            except TypeError:
                result = chatbot.ask(args.question, product_id=args.product)
        except (LLMError, LLMConfigurationError, ValueError, FileNotFoundError) as exc:
            print(f"Could not answer: {exc}")
            return 1
        if args.show_sources and isinstance(result, dict):
            print(result.get("answer", ""))
            print("\nSources:")
            for source in result.get("sources", []):
                print(
                    f"- [{source.get('rank')}] {source.get('title')} ({source.get('doc_id')}) score={source.get('score', 0):.4f}"
                )
        else:
            print(result["answer"] if isinstance(result, dict) else result)
        return 0

    print("RetailMind grounded support chat. Type 'quit' or 'exit' to leave.")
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
            try:
                result = chatbot.ask(
                    question, product_id=args.product, include_sources=args.show_sources
                )
            except TypeError:
                result = chatbot.ask(question, product_id=args.product)
            if args.show_sources and isinstance(result, dict):
                print(f"\nAssistant: {result.get('answer', '')}")
                for source in result.get("sources", []):
                    print(
                        f"  [{source.get('rank')}] {source.get('title')} ({source.get('doc_id')}) score={source.get('score', 0):.4f}"
                    )
                print()
            else:
                text_out = result["answer"] if isinstance(result, dict) else result
                print(f"\nAssistant: {text_out}\n")
        except (LLMError, LLMConfigurationError, ValueError, FileNotFoundError) as exc:
            print(f"Error: {exc}")
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
