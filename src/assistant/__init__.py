"""RetailMind AI — assistant with support chat and spoken replies."""

from .chatbot import SupportChatbot, retrieve_context
from .client import LLMClient, LLMConfigurationError, LLMError
from .prompts import build_chat_messages, build_system_prompt
from .rag_chatbot import GroundedSupportChatbot
from .service import answer, build_summaries, get_chatbot, search_catalog, speak
from .summarizer import ReviewSummarizer, chunk_texts, summarize_reviews
from .tts import VoiceSynthesizer, synthesize_support_reply

__all__ = [
    "GroundedSupportChatbot",
    "LLMClient",
    "LLMConfigurationError",
    "LLMError",
    "ReviewSummarizer",
    "SupportChatbot",
    "VoiceSynthesizer",
    "answer",
    "build_chat_messages",
    "build_summaries",
    "build_system_prompt",
    "chunk_texts",
    "get_chatbot",
    "retrieve_context",
    "search_catalog",
    "speak",
    "summarize_reviews",
    "synthesize_support_reply",
]
