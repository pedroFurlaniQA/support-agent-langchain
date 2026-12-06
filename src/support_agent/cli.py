"""Command line: ask, serve, eval, providers."""
from __future__ import annotations

import argparse
import json
import sys

from .config import get_settings
from .llm import NoProviderError, choose, detect


def _service():
    from .service import SupportService
    try:
        return SupportService()
    except NoProviderError as exc:
        sys.exit(f"error: {exc}")


def cmd_providers(_: argparse.Namespace) -> int:
    settings = get_settings()
    found = detect(settings)
    try:
        chain = [p.name for p in choose(settings, found)]
    except NoProviderError as exc:
        chain = [f"error: {exc}"]
    print(f"LLM_PROVIDERS={settings.llm_providers}")
    for p in found:
        print(f"  {'yes' if p.available else ' no'}  {p.name:<10} {p.model:<22} {p.reason}")
    print(f"chain: {' -> '.join(chain)}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    service = _service()
    response = service.ask(args.message, args.thread)
    if args.json:
        print(response.model_dump_json(indent=2))
        return 0
    print(response.answer)
    meta = [f"status={response.status}", f"tools={[c.name for c in response.tool_calls]}",
            f"models={response.models}", f"latency={response.latency_ms}ms"]
    if response.citations:
        meta.append(f"citations={response.citations}")
    if response.flags:
        meta.append(f"flags={response.flags}")
    if response.pending_action:
        meta.append(f"pending={response.pending_action.tool}{response.pending_action.args}")
        meta.append(f"thread={response.thread_id}")
    print("  " + "  ".join(meta))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    uvicorn.run("support_agent.api:app", host=args.host, port=args.port)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .evals import load_cases, run, summarize, write_report
    service = _service()
    results = run(service, load_cases(), use_judge=args.judge)
    summary = summarize(results, args.threshold)
    path = write_report(service, results, summary)
    print(f"chain: {' -> '.join(p.name for p in service.chain)}")
    print(f"{'case':<22} {'category':<11} result  failed checks")
    for r in results:
        failed = ", ".join(k for k, v in r.checks.items() if not v)
        print(f"{r.id:<22} {r.category:<11} {'PASS' if r.passed else 'FAIL':<7} {failed}")
    print(f"\npass rate {summary['pass_rate']:.0%} (threshold {args.threshold:.0%}), "
          f"guardrails {'all pass' if summary['guardrails_all_pass'] else 'FAILED'}, "
          f"by category {json.dumps(summary['by_category'])}")
    print(f"gate: {summary['gate'].upper()}   report: {path.relative_to(path.parents[2])}")
    return 0 if summary["gate"] == "pass" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="support-agent")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("providers", help="show which LLM providers are available and the chain in use")

    ask = sub.add_parser("ask", help="ask one question")
    ask.add_argument("message")
    ask.add_argument("--thread", default=None)
    ask.add_argument("--json", action="store_true")

    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    ev = sub.add_parser("eval", help="run the golden set and apply the quality gate")
    ev.add_argument("--threshold", type=float, default=0.9)
    ev.add_argument("--judge", action="store_true", help="add an LLM-as-judge faithfulness check")

    args = parser.parse_args(argv)
    handlers = {"providers": cmd_providers, "ask": cmd_ask, "serve": cmd_serve, "eval": cmd_eval}
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
