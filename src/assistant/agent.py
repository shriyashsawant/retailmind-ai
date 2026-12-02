"""Day 21 agent: tool-using assistant for order/inventory + grounded RAG answers."""

from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from ..config import AGENT_MAX_HISTORY, ONLINE_RETAIL_FILE, RAG_INDEX_DIR, RAG_TOP_K
from .client import LLMClient, LLMError
from .rag_chatbot import GroundedSupportChatbot
from .tools import make_retail_tools

AGENT_SYSTEM_PROMPT = """You are RetailMind's support agent.
You can both answer questions and take actions.

Use tools when needed:
- check_order_status: for order/invoice/purchase/cancellation status. Requires invoice_no.
- check_inventory: for stock/inventory/product movement. Requires stock_code.
- search_knowledge_base: for product/policy/support questions that need catalog or policy knowledge.

Rules:
- Pick the right tool based on the user's request.
- If the user asks a multi-part question, use multiple tools as needed.
- If a tool returns "not found" or no useful data, say that clearly and politely; do not guess.
- For knowledge answers, rely on search_knowledge_base results and be clear when information is missing.
- Keep answers concise and helpful.
"""


def _message_text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "".join(parts).strip()
    return str(content or "").strip()


class RetailMindAgent:
    """Simple LangChain agent with retail tools and RAG knowledge tool."""

    def __init__(
        self,
        llm=None,
        tools=None,
        rag_chatbot=None,
        retail_data_path=ONLINE_RETAIL_FILE,
        index_dir=RAG_INDEX_DIR,
        top_k=RAG_TOP_K,
        max_history=AGENT_MAX_HISTORY,
        agent=None,
    ):
        self.llm = llm or LLMClient()
        self.retail_data_path = retail_data_path
        self.rag_chatbot = rag_chatbot
        self.index_dir = index_dir
        self.top_k = top_k
        self.max_history = max_history
        self.history = []
        self.tools = tools or self._build_tools()
        self.agent = agent or create_agent(self.llm.as_langchain_model(), self.tools, system_prompt=AGENT_SYSTEM_PROMPT)

    def _get_rag_chatbot(self):
        if self.rag_chatbot is None:
            self.rag_chatbot = GroundedSupportChatbot(index_dir=self.index_dir, top_k=self.top_k)
        return self.rag_chatbot

    def _build_tools(self):
        retail_tools = make_retail_tools(path=str(self.retail_data_path))

        @tool("search_knowledge_base")
        def search_knowledge_base(question: str) -> str:
            """Search the RetailMind knowledge base for product, policy, shipping, return, warranty, or general support questions. Use this when the user asks for information not answered by order/inventory tools."""
            try:
                result = self._get_rag_chatbot().ask(question, include_sources=True)
            except Exception as exc:
                return f"Knowledge base lookup failed: {exc}"
            answer = result.get("answer", "") if isinstance(result, dict) else str(result)
            sources = result.get("sources", []) if isinstance(result, dict) else []
            if not sources:
                return answer
            labels = ", ".join(str(s.get("doc_id")) for s in sources[:3] if s.get("doc_id"))
            return f"{answer}\nSources: {labels}" if labels else answer

        return [*retail_tools, search_knowledge_base]

    def reset(self):
        self.history.clear()

    @property
    def conversation_history(self):
        return [dict(turn) for turn in self.history]

    def ask(self, question, product_id=None, include_sources=False):
        """Ask the agent; product_id is kept for the existing assistant API."""
        question = str(question or "").strip()
        if not question:
            raise ValueError("question must not be empty")
        messages = []
        for turn in self.history[-self.max_history :]:
            role = turn.get("role")
            content = turn.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=question))

        try:
            result = self.agent.invoke({"messages": messages})
        except Exception as exc:
            raise LLMError(f"The assistant could not answer: {exc}") from exc
        out_messages = result.get("messages", []) if isinstance(result, dict) else []
        answer = ""
        for msg in reversed(out_messages):
            if isinstance(msg, AIMessage):
                answer = _message_text(msg.content)
                if answer:
                    break
        if not answer and out_messages:
            answer = _message_text(getattr(out_messages[-1], "content", out_messages[-1]))
        if not answer:
            answer = "I couldn't find that information. Please contact a support specialist."

        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer})
        payload = {"question": question, "answer": answer}
        if include_sources:
            payload["sources"] = []
        return payload
