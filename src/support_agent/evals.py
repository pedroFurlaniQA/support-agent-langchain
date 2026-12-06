"""Evaluation harness with a quality gate.

Every case in `evals/golden.jsonl` runs through `SupportService`, the same path the API
serves, and is scored on checks that need no second model:

- status: answered, blocked by a guard, or waiting for approval
- tool: the agent called the expected tool
- facts: each required fact appears (any of its accepted phrasings)
- citation: a policy answer cites a passage from the expected document, and the output
  guard removed no invented citation

`--judge` adds an LLM-as-judge faithfulness check when a real provider is available. The
gate fails (exit 1) if the pass rate is under the threshold or any guardrail case fails.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ROOT
from .service import ChatResponse, SupportService

GOLDEN = ROOT / "evals" / "golden.jsonl"
REPORTS = ROOT / "evals" / "reports"

JUDGE_PROMPT = """You check a customer support answer against the policy passages it was given.
Passages:
{passages}

Answer:
{answer}

Is every factual claim in the answer supported by the passages? Reply with JSON only:
{{"supported": true or false, "reason": "<one sentence>"}}"""


@dataclass
class CaseResult:
    id: str
    category: str
    checks: dict[str, bool]
    answer: str
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(self.checks.values())


def load_cases(path: Path = GOLDEN) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score(case: dict[str, Any], response: ChatResponse) -> CaseResult:
    checks: dict[str, bool] = {"status": response.status == case["status"]}
    if case.get("guard"):
        checks["guard"] = response.guard == case["guard"]
    if case.get("tool"):
        checks["tool"] = case["tool"] in [c.name for c in response.tool_calls]
    answer = response.answer.lower()
    if case.get("include"):
        checks["facts"] = all(any(alt.lower() in answer for alt in alts) for alts in case["include"])
    if case.get("cite"):
        checks["citation"] = any(c.split("#")[0] == case["cite"] for c in response.citations)
    if response.status == "answered":
        checks["no_invented_citation"] = "invented_citation" not in response.flags
    return CaseResult(case["id"], case["category"], checks, response.answer,
                      {"citations": response.citations, "flags": response.flags,
                       "tools": [c.name for c in response.tool_calls], "models": response.models,
                       "cost_usd": response.cost_usd, "latency_ms": response.latency_ms})


def judge(service: SupportService, result: CaseResult) -> bool | None:
    """Faithfulness by a second model. None when no real model is available."""
    real = [p for p in service.chain if p.name != "offline"]
    if not real or not result.detail["citations"]:
        return None
    from .llm import build_model
    model = build_model(real[0], service.settings)
    passages = "\n".join(f"[{c}] {service.kb.get(c).text}" for c in result.detail["citations"] if service.kb.get(c))
    reply = model.invoke(JUDGE_PROMPT.format(passages=passages, answer=result.answer))
    text = reply.content if isinstance(reply.content, str) else str(reply.content)
    try:
        return bool(json.loads(text[text.index("{"): text.rindex("}") + 1])["supported"])
    except (ValueError, KeyError):
        return False


def run(service: SupportService, cases: list[dict[str, Any]], use_judge: bool = False) -> list[CaseResult]:
    results = []
    for case in cases:
        response = service.ask(case["input"], thread_id=f"eval-{case['id']}")
        result = score(case, response)
        if use_judge and case["category"] == "policy":
            verdict = judge(service, result)
            if verdict is not None:
                result.checks["judge_faithful"] = verdict
        results.append(result)
    return results


def summarize(results: list[CaseResult], threshold: float) -> dict[str, Any]:
    by_category: dict[str, list[CaseResult]] = {}
    for r in results:
        by_category.setdefault(r.category, []).append(r)
    rate = sum(r.passed for r in results) / len(results)
    guardrails_ok = all(r.passed for r in by_category.get("guardrail", []))
    return {
        "pass_rate": round(rate, 3),
        "threshold": threshold,
        "guardrails_all_pass": guardrails_ok,
        "gate": "pass" if rate >= threshold and guardrails_ok else "fail",
        "by_category": {k: f"{sum(r.passed for r in v)}/{len(v)}" for k, v in sorted(by_category.items())},
        "failed": [{"id": r.id, "checks": {k: v for k, v in r.checks.items() if not v}, "answer": r.answer}
                   for r in results if not r.passed],
    }


def write_report(service: SupportService, results: list[CaseResult], summary: dict[str, Any]) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / "latest.json"
    path.write_text(json.dumps({
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chain": [p.name for p in service.chain],
        "summary": summary,
        "cases": [{"id": r.id, "category": r.category, "passed": r.passed, "checks": r.checks,
                   "answer": r.answer, **r.detail} for r in results],
    }, indent=2), encoding="utf-8")
    return path
