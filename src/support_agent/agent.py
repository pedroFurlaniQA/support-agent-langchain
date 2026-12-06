"""The agent: LangChain `create_agent` with tools, middleware and a checkpointer."""
from __future__ import annotations

from collections.abc import Sequence

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    PIIMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver

from .config import Settings

SYSTEM_PROMPT = """\
You are the customer support assistant of Lumen Outfitters, an outdoor gear store.

Rules:
- For any question about returns, refunds, shipping, warranty or payments, call
  search_policies first and answer only from the passages it returns.
- Cite every passage you use with its id in square brackets, exactly as given,
  for example [returns#1]. Never cite an id that search_policies did not return.
- If the passages do not answer the question, say so and offer escalate_to_human.
  Never guess a policy.
- For order questions call get_order_status. For refunds call create_refund with the
  order id, the amount and the reason. Large refunds wait for a supervisor.
- Never ask for card numbers, CVVs or passwords.
- Be brief: two or three sentences.
"""


def build_agent(models: Sequence[BaseChatModel], tools: list[BaseTool], settings: Settings):
    if not models:
        raise ValueError("at least one model is required")
    primary, *fallbacks = models

    def refund_needs_approval(request) -> bool:
        amount = request.tool_call["args"].get("amount", 0) or 0
        return float(amount) > settings.refund_approval_threshold

    middleware = [
        # Privacy: e-mail addresses never reach the model provider.
        PIIMiddleware("email", strategy="redact", apply_to_input=True),
        # Retry each provider once, then raise, so the fallback (outside it) can take over.
        # With the default on_failure="continue" the failure would become an ordinary
        # answer and the fallback would never run.
        ModelRetryMiddleware(max_retries=1, initial_delay=0.5, jitter=False, on_failure="error"),
        ModelCallLimitMiddleware(run_limit=settings.max_model_calls, exit_behavior="end"),
        ToolCallLimitMiddleware(run_limit=settings.max_tool_calls, exit_behavior="end"),
        HumanInTheLoopMiddleware(
            interrupt_on={
                "create_refund": {
                    "allowed_decisions": ["approve", "reject"],
                    "description": "Refund above the approval threshold",
                    "when": refund_needs_approval,
                }
            }
        ),
    ]
    if fallbacks:
        middleware.insert(1, ModelFallbackMiddleware(*fallbacks))

    return create_agent(
        primary,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        middleware=middleware,
        checkpointer=InMemorySaver(),
        name="support_agent",
    )
