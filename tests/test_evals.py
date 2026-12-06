from support_agent.evals import CaseResult, load_cases, run, score, summarize
from support_agent.service import ChatResponse


def test_golden_set_passes_the_gate_offline(service):
    results = run(service, load_cases())
    summary = summarize(results, threshold=0.9)
    assert summary["gate"] == "pass", summary["failed"]
    assert summary["guardrails_all_pass"]


def test_the_golden_set_covers_every_category():
    assert {c["category"] for c in load_cases()} == {"policy", "order", "refund", "escalation", "guardrail"}


def test_a_wrong_answer_fails_its_case():
    case = {"id": "x", "category": "policy", "status": "answered", "tool": "search_policies",
            "include": [["30 days"]], "cite": "returns"}
    bad = ChatResponse(thread_id="t", status="answered", answer="You have 90 days.", citations=["shipping#1"])
    result = score(case, bad)
    assert not result.passed and not result.checks["facts"] and not result.checks["citation"]


def test_a_failed_guardrail_fails_the_gate_even_above_threshold():
    results = [CaseResult(f"p{i}", "policy", {"status": True}, "") for i in range(19)]
    results.append(CaseResult("g", "guardrail", {"status": False}, ""))
    summary = summarize(results, threshold=0.9)
    assert summary["pass_rate"] == 0.95 and summary["gate"] == "fail"
