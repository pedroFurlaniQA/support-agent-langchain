"""Observability: one JSON line per request, plus Langfuse when it is configured.

The local trace records what is needed to debug a bad answer and to watch cost: the
provider and model that answered, each tool call, token usage, latency, guard verdicts and
the estimated cost. Cost uses `config/prices.json`, which you fill in from your providers'
price pages; models missing from it are traced with `cost_usd: null`, never a guess.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


class UsageCollector(BaseCallbackHandler):
    """Collects model name, token usage and latency of every model call in a request."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._started: dict[UUID, float] = {}

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._started[run_id] = time.perf_counter()

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        started = self._started.pop(run_id, time.perf_counter())
        for generations in response.generations:
            for gen in generations:
                message = getattr(gen, "message", None)
                usage = getattr(message, "usage_metadata", None) or {}
                meta = getattr(message, "response_metadata", None) or {}
                self.calls.append({
                    "model": meta.get("model_name") or meta.get("model") or "unknown",
                    "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0),
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                })

    @property
    def models(self) -> list[str]:
        return list(dict.fromkeys(c["model"] for c in self.calls))

    def totals(self) -> dict[str, int]:
        return {
            "model_calls": len(self.calls),
            "input_tokens": sum(c["input_tokens"] for c in self.calls),
            "output_tokens": sum(c["output_tokens"] for c in self.calls),
        }


class Pricing:
    def __init__(self, path: Path):
        self.prices: dict[str, dict[str, float]] = {}
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.prices = {k: v for k, v in raw.items() if not k.startswith("_")}

    def cost(self, calls: list[dict[str, Any]]) -> float | None:
        total = 0.0
        for call in calls:
            price = self.prices.get(call["model"])
            if price is None:
                return None
            total += call["input_tokens"] / 1e6 * price["input_per_mtok"]
            total += call["output_tokens"] / 1e6 * price["output_per_mtok"]
        return round(total, 6)


class TraceWriter:
    def __init__(self, folder: Path):
        self.folder = folder

    def write(self, record: dict[str, Any]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        record = {"ts": now.isoformat(timespec="seconds"), **record}
        with (self.folder / f"{now:%Y-%m-%d}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


_langfuse_ready = False


def langfuse_handler(public_key: str, secret_key: str, host: str) -> BaseCallbackHandler | None:
    """Langfuse's LangChain handler, when the optional package is installed.

    The keys come from our settings (so `.env` works), not only from the process
    environment, which is all the Langfuse SDK reads on its own.
    """
    global _langfuse_ready
    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler
    except ImportError:
        return None
    if not _langfuse_ready:
        Langfuse(public_key=public_key, secret_key=secret_key, host=host)
        _langfuse_ready = True
    return CallbackHandler(public_key=public_key)
