import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.assistant.rag_chatbot import GroundedSupportChatbot
from src.assistant.service import main as assistant_main
from src.rag.grounded import GroundedRAGAssistant, format_context
from src.rag.index import build_knowledge_base


class FakeEmbedder:
    model_name = "fake-embedder"

    def encode(self, texts):
        vectors = []
        for text in texts:
            lowered = str(text).lower()
            v = np.zeros(6, dtype=np.float32)
            if any(w in lowered for w in ["return", "refund", "unused"]):
                v[0] = 1.0
            if any(w in lowered for w in ["shipping", "delivery", "ship"]):
                v[1] = 1.0
            if any(w in lowered for w in ["warranty", "defect", "claim"]):
                v[2] = 1.0
            if any(w in lowered for w in ["headphone", "audio", "battery", "bluetooth"]):
                v[3] = 1.0
            if any(w in lowered for w in ["coffee", "kitchen", "brew"]):
                v[4] = 1.0
            if any(w in lowered for w in ["yoga", "fitness", "mat"]):
                v[5] = 1.0
            if not v.any():
                v[:] = 1.0
            vectors.append(v / np.linalg.norm(v))
        return np.asarray(vectors, dtype=np.float32)


class RecordingLLM:
    def __init__(self, reply="Grounded answer [policy-returns]"):
        self.reply = reply
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append(messages)
        return self.reply


class GroundedRAGTests(unittest.TestCase):
    def _kb(self, tmp):
        return build_knowledge_base(
            catalog_path="data/raw/product_catalog.json",
            styles_path=Path(tmp) / "missing-styles.csv",
            chunk_size=180,
            chunk_overlap=30,
            embedder=FakeEmbedder(),
        )

    def test_format_context_includes_source_labels(self):
        chunks = [
            {
                "doc_id": "policy-returns",
                "title": "Returns and refunds",
                "source": "policy",
                "text": "Unused items can be returned within 30 days.",
            }
        ]
        context = format_context(chunks)
        self.assertIn("[policy-returns]", context)
        self.assertIn("Returns and refunds", context)

    def test_grounded_assistant_returns_answer_and_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            kb = self._kb(tmp)
            llm = RecordingLLM()
            assistant = GroundedRAGAssistant(llm=llm, knowledge_base=kb, top_k=2)
            result = assistant.ask("How do I return an unused item?")
            self.assertEqual(result["answer"], "Grounded answer [policy-returns]")
            self.assertTrue(result["sources"])
            first = llm.calls[0][0]
            second = llm.calls[0][1]
            first_text = first.content if hasattr(first, "content") else first["content"]
            second_text = second.content if hasattr(second, "content") else second["content"]
            self.assertIn("Retrieved context", first_text)
            self.assertIn("return", first_text.lower())
            self.assertIn("How do I return an unused item?", second_text)

    def test_grounded_assistant_handles_missing_context_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            kb = self._kb(tmp)
            llm = RecordingLLM(
                reply="I don't have enough information in the knowledge base to answer that."
            )
            assistant = GroundedRAGAssistant(llm=llm, knowledge_base=kb, top_k=2)
            result = assistant.ask("Do you sell spaceships?")
            self.assertIn("don't have enough information", result["answer"].lower())
            self.assertIsInstance(result["sources"], list)

    def test_grounded_support_chatbot_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            kb = self._kb(tmp)
            bot = GroundedSupportChatbot(llm=RecordingLLM(reply="40 hours [product-RM-AUDIO-01]"), knowledge_base=kb)
            answer = bot.ask("How long is the battery life?")
            self.assertIn("40 hours", answer)
            self.assertEqual(len(bot.conversation_history), 2)
            bot.reset()
            self.assertEqual(bot.conversation_history, [])


class AssistantCLITests(unittest.TestCase):
    def test_ask_cli_can_show_sources(self):
        class FakeBot:
            def ask(self, question, product_id=None, include_sources=False):
                return {
                    "answer": "Return within 30 days [policy-returns]",
                    "sources": [
                        {
                            "rank": 1,
                            "title": "Returns and refunds",
                            "doc_id": "policy-returns",
                            "score": 0.99,
                        }
                    ],
                }

        buffer = io.StringIO()
        with patch("src.assistant.service.get_chatbot", return_value=FakeBot()):
            with redirect_stdout(buffer):
                code = assistant_main(["ask", "What is the return policy?", "--show-sources"])
        self.assertEqual(code, 0)
        out = buffer.getvalue()
        self.assertIn("Return within 30 days", out)
        self.assertIn("Sources:", out)
        self.assertIn("policy-returns", out)


if __name__ == "__main__":
    unittest.main()
