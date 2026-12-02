"""Day 22 LangGraph workflow for coordinating RetailMind support specialists."""

from __future__ import annotations

import json
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ..config import AGENT_MAX_HISTORY, ONLINE_RETAIL_FILE, RAG_INDEX_DIR, RAG_TOP_K
from .client import LLMClient, LLMError
from .rag_chatbot import GroundedSupportChatbot
from .tools import check_inventory_data, check_order_status_data

SUPERVISOR_PLAN_PROMPT = """You are the supervisor for RetailMind's customer support workflow.
Route the current request to one or more specialist agents. Available agents:
- support: grounded product, catalog, shipping, return, refund, warranty, or policy information
- order: order/invoice status, purchased items, or cancellation information
- inventory: stock, availability, sales, or product movement by stock code

Return only a JSON object in this form:
{"tasks":[{"agent":"support|order|inventory","query":"the relevant part of the user's request"}]}

Rules:
- Include every specialist needed to answer a multi-part request.
- Do not invent order numbers, stock codes, customer details, or facts.
- If a required identifier is missing, still route to the specialist so it can ask for it.
- Keep each task query grounded in the current request and short.
- Use one task per specialist, with no more than three tasks total.
"""

SUPERVISOR_FINAL_PROMPT = """You are the RetailMind workflow supervisor. Combine specialist results into one concise, helpful answer.
Use only the supplied results. Do not fill in missing facts or imply that a lookup succeeded when it did not.
Preserve any source labels included in grounded support answers. If a specialist says an identifier is needed, ask the user for it.
Return only the answer text.
"""


class WorkflowState(TypedDict):
    question: str
    recent_context: str
    tasks: list[dict]
    task_index: int
    next_agent: str
    results: list[dict]
    answer: str
    sources: list[dict]
    complete: bool


def _extract_json_object(text: str) -> dict | None:
    """Read the JSON object even when a model wraps it in a code fence."""
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start : end + 1])
    except (json.JSONDecodeError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _required_agents(question: str) -> list[str]:
    text = question.lower()
    agents = []
    has_order_intent = re.search(
        r"\b(invoice|order|purchase|purchased|cancel(?:led|lation)?)\b", text
    )
    has_invoice_id = re.search(r"\bC?\d{6}\b", question, re.I)
    if has_order_intent or has_invoice_id:
        agents.append("order")
    if re.search(
        r"\b(stock|inventory|availability|in stock|units? moved|product movement)\b",
        text,
    ):
        agents.append("inventory")
    if re.search(r"\b(policy|return|refund|shipping|delivery|warranty|catalog|feature|product details?)\b", text):
        agents.append("support")
    return agents or ["support"]


def _fallback_plan(question: str) -> list[dict]:
    return [{"agent": name, "query": question} for name in _required_agents(question)]


def _extract_invoice_no(text: str) -> str | None:
    labelled = re.search(
        r"\b(?:invoice|order)\s*(?:number|no\.?|#)?\s*[:#-]?\s*(C?\d{6})\b",
        text,
        re.I,
    )
    if labelled:
        return labelled.group(1).upper()
    match = re.search(r"\bC?\d{6}\b", text, re.I)
    return match.group(0).upper() if match else None


def _extract_stock_code(text: str) -> str | None:
    labelled = re.search(
        r"\b(?:stock(?:\s+code)?|sku|product\s+code)\b\s*(?:is|number|no\.?|#|:)?\s*([A-Z0-9][A-Z0-9-]{2,})",
        text,
        re.I,
    )
    return labelled.group(1).upper() if labelled else None


def _format_result(agent: str, content: dict | str) -> str:
    if isinstance(content, str):
        return content
    if agent == "support":
        return content.get("answer", "")
    if not content.get("ok"):
        return content.get("message", "The specialist could not complete that lookup.")
    if agent == "order":
        return (
            f"Invoice {content['invoice_no']} is {content['status']}. "
            f"Date: {content['invoice_date']}; items: {content['item_count']}; total: {content['total']}."
        )
    if agent == "inventory":
        return (
            f"Stock {content['stock_code']} ({content['description']}): "
            f"{content['sold_units']} sold, {content['returned_units']} returned, "
            f"net movement {content['net_units']}. Last seen {content['last_seen_date']}."
        )
    return ""


class RetailMindOrchestrator:
    """Supervisor graph that hands work to support, order, and inventory agents."""

    def __init__(
        self,
        llm=None,
        rag_chatbot=None,
        retail_data_path=ONLINE_RETAIL_FILE,
        index_dir=RAG_INDEX_DIR,
        top_k=RAG_TOP_K,
        max_history=AGENT_MAX_HISTORY,
    ):
        self.llm = llm or LLMClient()
        self.rag_chatbot = rag_chatbot
        self.retail_data_path = str(retail_data_path)
        self.index_dir = index_dir
        self.top_k = top_k
        self.max_history = max_history
        self.history = []
        self.last_workflow = None
        self.graph = self._build_graph()

    def _get_rag_chatbot(self):
        if self.rag_chatbot is None:
            self.rag_chatbot = GroundedSupportChatbot(index_dir=self.index_dir, top_k=self.top_k)
        return self.rag_chatbot

    def _plan_tasks(self, state: WorkflowState) -> list[dict]:
        prompt = (
            f"Recent conversation (for references only):\n{state['recent_context'] or '(none)'}\n\n"
            f"Current user request:\n{state['question']}"
        )
        try:
            raw = self.llm.chat(
                [
                    {"role": "system", "content": SUPERVISOR_PLAN_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=300,
                temperature=0,
            )
            parsed = _extract_json_object(raw) or {}
            proposed = parsed.get("tasks", [])
        except Exception:
            proposed = []

        tasks = []
        seen = set()
        if isinstance(proposed, list):
            for task in proposed:
                if not isinstance(task, dict):
                    continue
                agent = str(task.get("agent", "")).strip().lower()
                if agent not in {"support", "order", "inventory"} or agent in seen:
                    continue
                query = str(task.get("query", "")).strip() or state["question"]
                tasks.append({"agent": agent, "query": query})
                seen.add(agent)

        # The supervisor can refine the routing, while a small intent guard
        # ensures an obvious order/inventory/policy request is never dropped.
        for agent in _required_agents(state["question"]):
            if agent not in seen:
                tasks.append({"agent": agent, "query": state["question"]})
                seen.add(agent)
        if not tasks:
            tasks = _fallback_plan(state["question"])
        return tasks[:3]

    def _supervisor(self, state: WorkflowState):
        if not state["tasks"]:
            tasks = self._plan_tasks(state)
            return {"tasks": tasks, "task_index": 0, "next_agent": tasks[0]["agent"]}

        if state["task_index"] < len(state["tasks"]):
            task = state["tasks"][state["task_index"]]
            return {"next_agent": task["agent"]}

        sources = []
        for result in state["results"]:
            for source in result.get("sources", []):
                if source not in sources:
                    sources.append(source)
        evidence = [
            {
                "agent": result["agent"],
                "result": _format_result(result["agent"], result["content"]),
            }
            for result in state["results"]
        ]
        try:
            answer = self.llm.chat(
                [
                    {"role": "system", "content": SUPERVISOR_FINAL_PROMPT},
                    {
                        "role": "user",
                        "content": json.dumps(evidence, ensure_ascii=False),
                    },
                ],
                max_tokens=500,
                temperature=0.2,
            )
        except Exception:
            answer = "\n\n".join(
                _format_result(item["agent"], item["content"])
                for item in state["results"]
            )
        return {"answer": answer, "sources": sources, "complete": True, "next_agent": ""}

    def _run_support_agent(self, state: WorkflowState):
        task = state["tasks"][state["task_index"]]
        try:
            response = self._get_rag_chatbot().ask(task["query"], include_sources=True)
            if isinstance(response, dict):
                content = {
                    "answer": response.get("answer", ""),
                    "sources": response.get("sources", []),
                }
                sources = response.get("sources", [])
            else:
                content = {"answer": str(response), "sources": []}
                sources = []
        except Exception as exc:
            content = {"answer": f"The knowledge lookup could not be completed: {exc}", "sources": []}
            sources = []
        return self._record_result(state, "support", task, content, sources)

    def _run_order_agent(self, state: WorkflowState):
        task = state["tasks"][state["task_index"]]
        lookup_text = f"{state['recent_context']}\n{state['question']}"
        invoice_no = _extract_invoice_no(lookup_text)
        try:
            content = (
                check_order_status_data(invoice_no, path=self.retail_data_path)
                if invoice_no
                else {"ok": False, "message": "Please share the invoice or order number so I can check it."}
            )
        except Exception as exc:
            content = {"ok": False, "message": f"The order lookup could not be completed: {exc}"}
        return self._record_result(state, "order", task, content, [])

    def _run_inventory_agent(self, state: WorkflowState):
        task = state["tasks"][state["task_index"]]
        lookup_text = f"{state['recent_context']}\n{state['question']}"
        stock_code = _extract_stock_code(lookup_text)
        try:
            content = (
                check_inventory_data(stock_code, path=self.retail_data_path)
                if stock_code
                else {"ok": False, "message": "Please share the stock code so I can check its movement."}
            )
        except Exception as exc:
            content = {"ok": False, "message": f"The inventory lookup could not be completed: {exc}"}
        return self._record_result(state, "inventory", task, content, [])

    @staticmethod
    def _record_result(state, agent, task, content, sources):
        item = {
            "agent": agent,
            "query": task["query"],
            "content": content,
            "sources": sources,
        }
        return {
            "results": [*state["results"], item],
            "task_index": state["task_index"] + 1,
            "next_agent": "",
        }

    @staticmethod
    def _next_agent(state: WorkflowState):
        if state["complete"]:
            return END
        return state["next_agent"]

    def _build_graph(self):
        workflow = StateGraph(WorkflowState)
        workflow.add_node("supervisor", self._supervisor)
        workflow.add_node("support_agent", self._run_support_agent)
        workflow.add_node("order_agent", self._run_order_agent)
        workflow.add_node("inventory_agent", self._run_inventory_agent)
        workflow.add_edge(START, "supervisor")
        workflow.add_conditional_edges(
            "supervisor",
            self._next_agent,
            {
                "support": "support_agent",
                "order": "order_agent",
                "inventory": "inventory_agent",
                END: END,
            },
        )
        for specialist in ("support_agent", "order_agent", "inventory_agent"):
            workflow.add_edge(specialist, "supervisor")
        return workflow.compile()

    def reset(self):
        self.history.clear()
        self.last_workflow = None

    @property
    def conversation_history(self):
        return [dict(turn) for turn in self.history]

    def ask(self, question, product_id=None, include_sources=False):
        """Route a request through the supervisor and specialist graph."""
        question = str(question or "").strip()
        if not question:
            raise ValueError("question must not be empty")
        recent = self.history[-self.max_history :]
        recent_context = "\n".join(f"{turn['role']}: {turn['content']}" for turn in recent)
        initial_state = {
            "question": question,
            "recent_context": recent_context,
            "tasks": [],
            "task_index": 0,
            "next_agent": "",
            "results": [],
            "answer": "",
            "sources": [],
            "complete": False,
        }
        try:
            result = self.graph.invoke(initial_state)
        except Exception as exc:
            raise LLMError(f"The assistant workflow could not answer: {exc}") from exc

        answer = str(result.get("answer", "")).strip()
        if not answer:
            answer = "I couldn't find that information. Please contact a support specialist."
        self.last_workflow = {
            "tasks": result.get("tasks", []),
            "results": result.get("results", []),
        }
        self.history.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
        )
        payload = {
            "question": question,
            "answer": answer,
            "agents": [task["agent"] for task in result.get("tasks", [])],
        }
        if product_id:
            payload["product_id"] = product_id
        if include_sources:
            payload["sources"] = result.get("sources", [])
        return payload
