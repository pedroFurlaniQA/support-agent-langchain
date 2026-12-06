"""The application layer: guards, agent, approvals, tracing, in one place.

The API, the CLI and the evals all go through `SupportService`, so what the evals measure
is exactly what the API serves.
"""
from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from .agent import build_agent
from .config import Settings, get_settings
from .guards import check_input, check_output
from .knowledge import KnowledgeBase
from .llm import Provider, build_model, choose, detect
from .tools import Backoffice, build_tools
from .tracing import Pricing, TraceWriter, UsageCollector, langfuse_handler

Status = Literal["answered", "blocked", "approval_required"]


class ToolCallRecord(BaseModel):
    name: str
    args: dict[str, Any]


class PendingAction(BaseModel):
    tool: str
    args: dict[str, Any]
    description: str = ""


class ChatResponse(BaseModel):
    thread_id: str
    status: Status
    answer: str
    citations: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    pending_action: PendingAction | None = None
    guard: str = "ok"
    flags: list[str] = Field(default_factory=list)
    models: list[str] = Field(default_factory=list)
    usage: dict[str, int] = Field(default_factory=dict)
    cost_usd: float | None = None
    latency_ms: float = 0.0
    trace_id: str = ""


class UnknownThreadError(LookupError):
    pass


class ProvidersUnavailableError(RuntimeError):
    """Every provider in the chain failed, retries and fallbacks included."""


class SupportService:
    def __init__(self, settings: Settings | None = None, chain: list[Provider] | None = None):
        self.settings = settings or get_settings()
        self.providers = detect(self.settings) if chain is None else chain
        self.chain = choose(self.settings, self.providers) if chain is None else chain
        self.kb = KnowledgeBase.from_dir(self.settings.data_dir / "policies")
        self.office = Backoffice.from_file(self.settings.data_dir / "orders.json")
        models = [build_model(p, self.settings) for p in self.chain]
        self.agent = build_agent(models, build_tools(self.kb, self.office), self.settings)
        self.pricing = Pricing(self.settings.prices_file)
        self.traces = TraceWriter(self.settings.traces_dir)
        self._pending: dict[str, PendingAction] = {}

    # ------------------------------------------------------------------ public API

    def ask(self, message: str, thread_id: str | None = None) -> ChatResponse:
        thread_id = thread_id or uuid.uuid4().hex
        started = time.perf_counter()
        verdict = check_input(message)
        if not verdict.allowed:
            response = ChatResponse(thread_id=thread_id, status="blocked", answer=verdict.message,
                                    guard=verdict.category)
            return self._finish(response, started, message, UsageCollector())
        return self._run({"messages": [{"role": "user", "content": message}]}, thread_id, started, message)

    def decide(self, thread_id: str, approve: bool, note: str = "") -> ChatResponse:
        if thread_id not in self._pending:
            raise UnknownThreadError(f"no action is waiting for approval in thread {thread_id}")
        self._pending.pop(thread_id)
        decision: dict[str, Any] = {"type": "approve"} if approve else {
            "type": "reject", "message": note or "Refund declined by supervisor."}
        return self._run(Command(resume={"decisions": [decision]}), thread_id, time.perf_counter(),
                         f"<decision: {decision['type']}>")

    def stream(self, message: str, thread_id: str | None = None) -> Iterator[dict[str, Any]]:
        """Server-sent events: tool calls as they happen, answer tokens, then the final response.

        Token streaming needs a provider that streams; the offline model sends the answer
        in one chunk. The final event is the same guarded response `ask` returns.
        """
        thread_id = thread_id or uuid.uuid4().hex
        started = time.perf_counter()
        verdict = check_input(message)
        if not verdict.allowed:
            response = ChatResponse(thread_id=thread_id, status="blocked", answer=verdict.message,
                                    guard=verdict.category)
            yield {"event": "final", "data": self._finish(response, started, message, UsageCollector()).model_dump()}
            return
        usage = UsageCollector()
        config = self._config(thread_id, usage)
        payload = {"messages": [{"role": "user", "content": message}]}
        for chunk, meta in self.agent.stream(payload, config, stream_mode="messages"):
            if meta.get("langgraph_node") != "model":
                continue
            for call in getattr(chunk, "tool_calls", None) or []:
                if call.get("name"):
                    yield {"event": "tool", "data": {"name": call["name"], "args": call.get("args", {})}}
            if isinstance(chunk.content, str) and chunk.content:
                yield {"event": "token", "data": chunk.content}
        state = self.agent.get_state(config)
        response = self._respond(thread_id, state.values["messages"], list(state.interrupts))
        yield {"event": "final", "data": self._finish(response, started, message, usage).model_dump()}

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "chain": [p.name for p in self.chain],
            "providers": [p.__dict__ for p in self.providers],
            "langfuse": self.settings.langfuse_enabled,
        }

    # ------------------------------------------------------------------ internals

    def _config(self, thread_id: str, usage: UsageCollector) -> dict[str, Any]:
        callbacks: list[Any] = [usage]
        if self.settings.langfuse_enabled:
            s = self.settings
            handler = langfuse_handler(s.langfuse_public_key, s.langfuse_secret_key, s.langfuse_host)
            if handler is not None:
                callbacks.append(handler)
        return {"configurable": {"thread_id": thread_id}, "callbacks": callbacks,
                "metadata": {"thread_id": thread_id}}

    def _run(self, payload: Any, thread_id: str, started: float, logged_input: str) -> ChatResponse:
        usage = UsageCollector()
        try:
            result = self.agent.invoke(payload, self._config(thread_id, usage), version="v2")
        except Exception as exc:  # noqa: BLE001 - provider SDKs raise many types
            self.traces.write({"thread_id": thread_id, "input": logged_input, "status": "error",
                               "error": f"{type(exc).__name__}: {exc}", "model_calls": usage.calls})
            raise ProvidersUnavailableError(
                f"no provider in the chain ({', '.join(p.name for p in self.chain)}) could answer") from exc
        response = self._respond(thread_id, result.value["messages"], list(result.interrupts))
        return self._finish(response, started, logged_input, usage)

    def _respond(self, thread_id: str, messages: list[BaseMessage], interrupts: list[Any]) -> ChatResponse:
        turn = _current_turn(messages)
        calls = [ToolCallRecord(name=c["name"], args=c["args"])
                 for m in turn if isinstance(m, AIMessage) for c in m.tool_calls]
        if interrupts:
            request = interrupts[0].value["action_requests"][0]
            pending = PendingAction(tool=request["name"], args=request["args"],
                                    description=request.get("description", ""))
            self._pending[thread_id] = pending
            return ChatResponse(
                thread_id=thread_id, status="approval_required", tool_calls=calls, pending_action=pending,
                answer="This refund needs a supervisor's approval. I'll confirm as soon as it is reviewed.")
        retrieved = {line[1:line.index("]")] for m in turn if isinstance(m, ToolMessage)
                     and m.name == "search_policies" for line in str(m.content).splitlines()
                     if line.startswith("[") and "]" in line}
        final = next((m for m in reversed(turn) if isinstance(m, AIMessage) and not m.tool_calls), None)
        text = _text(final.content) if final else ""
        out = check_output(text, retrieved, any(c.name == "search_policies" for c in calls))
        return ChatResponse(thread_id=thread_id, status="answered", answer=out.answer,
                            citations=out.citations, tool_calls=calls, flags=out.flags)

    def _finish(self, response: ChatResponse, started: float, logged_input: str,
                usage: UsageCollector) -> ChatResponse:
        response.latency_ms = round((time.perf_counter() - started) * 1000, 1)
        response.models = usage.models
        response.usage = usage.totals()
        response.cost_usd = self.pricing.cost(usage.calls) if usage.calls else 0.0
        response.trace_id = uuid.uuid4().hex
        self.traces.write({
            "trace_id": response.trace_id, "thread_id": response.thread_id, "input": logged_input,
            "status": response.status, "guard": response.guard, "flags": response.flags,
            "answer": response.answer, "citations": response.citations,
            "tool_calls": [c.model_dump() for c in response.tool_calls],
            "model_calls": usage.calls, "cost_usd": response.cost_usd, "latency_ms": response.latency_ms,
        })
        return response


def _current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i + 1:]
    return messages


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content blocks (Anthropic and others)
        return " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return json.dumps(content)
