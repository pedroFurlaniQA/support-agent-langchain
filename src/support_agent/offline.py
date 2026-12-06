"""A scripted chat model for running without an API key.

It is a real LangChain `BaseChatModel` that emits real tool calls, so offline mode runs the
same agent graph, middleware, tools, guards, API and evals as a hosted model. Its decisions
are keyword rules and its answers quote the tool results, so the text is plain but the
behaviour is deterministic, which is what tests and CI need.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

_ORDER = re.compile(r"\bA-\d{4}\b", re.IGNORECASE)
_AMOUNT = re.compile(r"\$\s?(\d+(?:\.\d{1,2})?)")
_HUMAN = re.compile(r"\b(human|real person|someone|manager|agent)\b", re.IGNORECASE)


class ScriptedChatModel(BaseChatModel):
    """Keyword-driven stand-in for an LLM, with tool calling."""

    model_name: str = "offline-scripted"

    @property
    def _llm_type(self) -> str:
        return "offline-scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":  # noqa: ARG002
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            message = AIMessage(content=_answer_from_tools(messages))
        else:
            message = _decide(_last_human_text(messages))
        words = sum(len(str(m.content).split()) for m in messages)
        message.usage_metadata = {
            "input_tokens": words, "output_tokens": len(str(message.content).split()) + 5,
            "total_tokens": words + len(str(message.content).split()) + 5,
        }
        message.response_metadata = {"model_name": self.model_name}
        return ChatResult(generations=[ChatGeneration(message=message)])


def _last_human_text(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


def _call(name: str, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}"}])


def _decide(text: str) -> AIMessage:
    order = _ORDER.search(text)
    amount = _AMOUNT.search(text)
    if order and amount and "refund" in text.lower():
        return _call("create_refund", order_id=order.group(0).upper(),
                     amount=float(amount.group(1)), reason="customer request")
    if order:
        return _call("get_order_status", order_id=order.group(0).upper())
    if _HUMAN.search(text):
        return _call("escalate_to_human", summary=text)
    return _call("search_policies", query=text)


def _answer_from_tools(messages: list[BaseMessage]) -> str:
    results: list[ToolMessage] = []
    for m in reversed(messages):
        if isinstance(m, ToolMessage):
            results.append(m)
        else:
            break
    parts = [_answer_one(m) for m in reversed(results)]
    return " ".join(p for p in parts if p)


def _answer_one(result: ToolMessage) -> str:
    content = str(result.content)
    if result.name == "search_policies":
        if content.startswith("NO_MATCH"):
            return "I could not find that in our policies, so I can't confirm it. I can hand you to a human agent."
        quoted, first_doc = [], None
        for line in content.splitlines()[:2]:  # the best passage, plus the next one from the same document
            chunk_id, _, text = line.partition("] ")
            chunk_id = chunk_id.lstrip("[")
            doc = chunk_id.split("#")[0]
            if first_doc is None or doc == first_doc:
                quoted.append(f"{text} [{chunk_id}]")
                first_doc = doc
        return " ".join(quoted)
    if result.name == "get_order_status":
        if content.startswith("ERROR"):
            return content.removeprefix("ERROR: ").capitalize()
        order = json.loads(content)
        status = order["status"].replace("_", " ")
        extra = ""
        if order.get("eta"):
            extra = f", expected on {order['eta']}"
        elif order.get("delivered_on"):
            extra = f" on {order['delivered_on']}"
        carrier = f" with {order['carrier']}" if order.get("carrier") and status == "in transit" else ""
        return f"Order {order['order_id']} is {status}{carrier}{extra}."
    if result.name == "create_refund":
        if content.startswith("REFUND_CREATED"):
            return "Done: " + content.removeprefix("REFUND_CREATED: ") + " It reaches your original payment method within 5 business days."
        if "rejected" in content.lower() or "declined" in content.lower():
            return "A supervisor reviewed the refund and did not approve it, so no refund was made."
        return content.removeprefix("ERROR: ")
    if result.name == "escalate_to_human":
        return content.removeprefix("ESCALATED: ").capitalize()
    return content
