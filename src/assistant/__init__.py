"""RetailMind AI — assistant with support chat and spoken replies."""

from .agent import RetailMindAgent
from .chatbot import SupportChatbot, retrieve_context
from .client import LLMClient, LLMConfigurationError, LLMError
from .lora import LoRAChatModel, build_lora_dataset, build_lora_examples, train_lora
from .orchestrator import RetailMindOrchestrator
from .prompts import build_chat_messages, build_system_prompt
from .rag_chatbot import GroundedSupportChatbot
from .service import answer, build_summaries, get_agent, get_chatbot, search_catalog, speak
from .summarizer import ReviewSummarizer, chunk_texts, summarize_reviews
from .tools import check_inventory_data, check_order_status_data, make_retail_tools
from .tts import VoiceSynthesizer, synthesize_support_reply

__all__ = [
    "GroundedSupportChatbot",
    "RetailMindAgent",
    "RetailMindOrchestrator",
    "LoRAChatModel",
    "LLMClient",
    "LLMConfigurationError",
    "LLMError",
    "ReviewSummarizer",
    "SupportChatbot",
    "VoiceSynthesizer",
    "answer",
    "build_chat_messages",
    "build_lora_dataset",
    "build_lora_examples",
    "build_summaries",
    "build_system_prompt",
    "chunk_texts",
    "check_inventory_data",
    "check_order_status_data",
    "get_agent",
    "get_chatbot",
    "make_retail_tools",
    "retrieve_context",
    "search_catalog",
    "speak",
    "summarize_reviews",
    "synthesize_support_reply",
    "train_lora",
]
