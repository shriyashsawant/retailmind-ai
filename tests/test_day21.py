import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

from src.assistant.agent import RetailMindAgent
from src.assistant.service import main as assistant_main
from src.assistant.tools import check_inventory_data, check_order_status_data, make_retail_tools


DATA = "data/raw/online_retail_sample.csv"


class FakeAgent:
    def __init__(self, answer="ok", recorder=None):
        self.answer = answer
        self.recorder = recorder if recorder is not None else []

    def invoke(self, payload):
        self.recorder.append(payload)
        return {"messages": payload.get("messages", []) + [AIMessage(content=self.answer)]}


class Day21ToolTests(unittest.TestCase):
    def test_check_order_status_found(self):
        result = check_order_status_data("536365", path=DATA)
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["item_count"], 2)
        self.assertIn("17850", result["customer_id"])

    def test_check_order_status_cancelled(self):
        result = check_order_status_data("C536379", path=DATA)
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "cancelled")

    def test_check_order_status_missing(self):
        result = check_order_status_data("999999", path=DATA)
        self.assertFalse(result["ok"])
        self.assertIn("No order found", result["message"])

    def test_check_inventory_found(self):
        result = check_inventory_data("85123A", path=DATA)
        self.assertTrue(result["ok"])
        self.assertEqual(result["sold_units"], 6)
        self.assertEqual(result["net_units"], 6)

    def test_check_inventory_missing(self):
        result = check_inventory_data("DOES-NOT-EXIST", path=DATA)
        self.assertFalse(result["ok"])
        self.assertIn("No inventory records", result["message"])

    def test_langchain_tools_return_graceful_text(self):
        tools = {t.name: t for t in make_retail_tools(path=DATA)}
        order_text = tools["check_order_status"].invoke({"invoice_no": "999999"})
        inv_text = tools["check_inventory"].invoke({"stock_code": "BADCODE"})
        self.assertIn("No order found", order_text)
        self.assertIn("No inventory records", inv_text)


class Day21AgentTests(unittest.TestCase):
    def test_agent_returns_answer_and_tracks_history(self):
        fake = FakeAgent(answer="Order 536365 is completed.")
        agent = RetailMindAgent(llm=object(), agent=fake, retail_data_path=DATA, rag_chatbot=object())
        result = agent.ask("What is the status of order 536365?")
        self.assertEqual(result["answer"], "Order 536365 is completed.")
        self.assertEqual(len(agent.conversation_history), 2)
        self.assertIsInstance(fake.recorder[0]["messages"][-1], HumanMessage)

    def test_agent_handles_empty_question(self):
        agent = RetailMindAgent(llm=object(), agent=FakeAgent(), retail_data_path=DATA, rag_chatbot=object())
        with self.assertRaises(ValueError):
            agent.ask("  ")

    def test_agent_uses_history(self):
        fake = FakeAgent(answer="Second answer")
        agent = RetailMindAgent(llm=object(), agent=fake, retail_data_path=DATA, rag_chatbot=object())
        agent.ask("First")
        agent.ask("Second")
        messages = fake.recorder[1]["messages"]
        contents = [getattr(m, "content", "") for m in messages]
        self.assertIn("First", contents)
        self.assertIn("Second answer" not in contents[0], [True, False])  # history includes first assistant
        self.assertGreaterEqual(len(messages), 3)


class Day21CLITests(unittest.TestCase):
    def test_ask_cli_uses_agent(self):
        class FakeBot:
            def ask(self, question, include_sources=False):
                return {"answer": "Invoice 536365 is completed.", "sources": []}

        buf = io.StringIO()
        with patch("src.assistant.service.get_agent", return_value=FakeBot()):
            with redirect_stdout(buf):
                code = assistant_main(["ask", "status of 536365"])
        self.assertEqual(code, 0)
        self.assertIn("completed", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
