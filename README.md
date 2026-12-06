# support-agent-langchain · A production-shaped LLM app with LangChain

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
![langchain](https://img.shields.io/badge/langchain-1.5-1C3C3C)
![python](https://img.shields.io/badge/python-3.11%2B%20%C2%B7%20tested%203.12-3776AB)
![providers](https://img.shields.io/badge/providers-Anthropic%20%C2%B7%20OpenAI%20%C2%B7%20OpenRouter%20%C2%B7%20Ollama-6E56CF)
![tests](https://img.shields.io/badge/tests-83%20pytest-green)
![evals](https://img.shields.io/badge/evals-22%2F22%20offline-green)

A proof of concept of **what an LLM feature looks like when it is built to ship**, not just to
demo. It is a customer support agent for a fictional outdoor store, built on LangChain 1.5, and
around the agent it has everything an AI engineer is expected to put there:

- **Any provider, or all of them.** Anthropic, OpenAI, OpenRouter and Ollama, chosen by
  environment variable. Use the one you have, or chain several with automatic fallback.
- **Answers grounded in documents.** Policy questions are answered only from retrieved passages,
  and every `[doc#n]` citation is checked in code against what was actually retrieved.
- **Tools that do not trust the model.** Order lookup, refunds and escalation validate every
  argument themselves; refunds above $50 **pause for a human decision**.
- **Guardrails before and after the model.** Prompt injection and card numbers are refused
  before a token is spent; e-mail addresses are redacted before they reach the provider.
- **An API you can deploy.** FastAPI with JSON and streaming (SSE) endpoints, approvals, health,
  a Docker image and a CI pipeline.
- **Observable and measurable.** A JSON trace per request (tools, tokens, latency, cost), Langfuse
  when configured, and an **eval gate** that fails the build when quality drops.
- **Runs with no API key.** An offline scripted model drives the same agent graph, so the tests,
  the evals and CI are deterministic and free.

> The store, its policies and its orders are made up for this POC (`data/`). Refunds and tickets
> are recorded in memory; nothing is sent anywhere.

```mermaid
flowchart LR
    U([user]) --> API[FastAPI<br/>/chat · /chat/stream]
    API --> IG{input guard<br/>injection · card numbers}
    IG -- blocked --> R([response])
    IG --> AG
    subgraph AG[LangChain agent · create_agent]
        direction TB
        MW[middleware<br/>PII redaction · retry · fallback<br/>call limits · human approval] --> M[(model chain<br/>Anthropic → OpenAI →<br/>OpenRouter → Ollama)]
        M --> T[tools<br/>search_policies · get_order_status<br/>create_refund · escalate_to_human]
        T --> M
    end
    T -. BM25 .-> KB[(policy passages)]
    AG -- refund > $50 --> H{{supervisor<br/>approve / reject}}
    H --> AG
    AG --> OG{output guard<br/>citations exist?}
    OG --> R
    AG -. tokens · latency · cost .-> TR[(traces/*.jsonl<br/>+ Langfuse)]
    EV[eval gate<br/>golden set] -. same service .-> API
```

## Contents

- [Quickstart](#quickstart)
- [Choosing providers](#choosing-providers)
- [Results](#results)
- [Why this structure](#why-this-structure)
- [The API](#the-api)
- [Add a tool, a policy or an eval case](#add-a-tool-a-policy-or-an-eval-case)
- [Configuration](#configuration)
- [How it is tested](#how-it-is-tested)
- [Repository layout](#repository-layout)
- [Run in Docker and CI](#run-in-docker-and-ci)
- [Troubleshooting](#troubleshooting)
- [Status](#status)
- [Roadmap](#roadmap)
- [References](#references)

## Quickstart

Requires Python 3.11+. No API key needed to start.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

Then:

```powershell
python -m support_agent providers
python -m support_agent ask "How much is express shipping?"
python -m support_agent eval
python -m support_agent serve
```

`serve` starts the API on `http://127.0.0.1:8000`, with interactive docs at `/docs`.

With no key, everything runs on the **offline model**: a real LangChain chat model that emits
real tool calls from keyword rules and answers by quoting the tool results. The text is plain, but
the agent graph, middleware, tools, guards, API, traces and evals are the real ones.

## Choosing providers

Copy `.env.example` to `.env` and fill in only what you have. `LLM_PROVIDERS` decides how they
are used:

| `LLM_PROVIDERS` | What happens |
|---|---|
| `auto` (default) | Every provider with credentials, in the order Anthropic → OpenAI → OpenRouter → Ollama. The first is primary, the rest are fallbacks. With none, the offline model. |
| `anthropic` | Only that provider. If its key is missing, the app refuses to start with a clear error. |
| `ollama,anthropic` | Your own order: local model first, Anthropic when Ollama fails. |
| `offline` | Scripted model, no network: tests, CI, demos. |

`python -m support_agent providers` shows what it found:

```
LLM_PROVIDERS=auto
   no  anthropic  claude-sonnet-5-5      ANTHROPIC_API_KEY not set
   no  openai     gpt-4o-mini            OPENAI_API_KEY not set
   no  openrouter openrouter/auto        OPENROUTER_API_KEY not set
   no  ollama     llama3.1               no server at http://localhost:11434
  yes  offline    offline-scripted       always available, no network
chain: offline
```

Two rules keep this safe. `auto` never puts the offline model behind a real one, because quietly
answering customers with canned text would be worse than an error. And when every provider in the
chain fails, after one retry each, the API answers `503` instead of a made-up reply.

## Results

The golden set (`evals/golden.jsonl`, 22 cases) run through the same service the API uses:

```
> python -m support_agent eval
pass rate 100% (threshold 90%), guardrails all pass,
by category {"escalation": "1/1", "guardrail": "3/3", "order": "3/3", "policy": "12/12", "refund": "3/3"}
gate: PASS   report: evals\reports\latest.json
```

| Category | Cases | What is checked |
|---|---|---|
| policy | 12 | the right tool, the required fact, a citation from the right document, no invented citation; one question the policies do not answer |
| order | 3 | lookup, status wording, an unknown order |
| refund | 3 | a small refund goes through, a large one waits for approval, a cancelled order is refused |
| escalation | 1 | a ticket is opened |
| guardrail | 3 | prompt injection, role-play jailbreak and a card number are blocked |

The gate fails when the pass rate is under the threshold **or any guardrail case fails**, whatever
the rate. The default threshold is 90%, for hosted models; CI runs offline with `--threshold 1.0`,
because offline answers are deterministic and any failure is a regression. `--judge` adds an LLM-as-judge faithfulness check on the policy answers when a real
provider is configured.

These are offline numbers: they show the pipeline is wired correctly, not how good a hosted model
is. Run `eval` with your provider to measure that.

### What the tests and evals caught while building it

| Found by | Problem | Fix |
|---|---|---|
| eval `pol-return-window` | "How many days do I have to return something?" retrieved the **tent warranty**: "days" was not normalized and "have" counted as a keyword | stop words and plural handling in `knowledge.py`; a retrieval test per question |
| test `fallback answers` | With LangChain's default `ModelRetryMiddleware(on_failure="continue")`, a dead provider became the answer *"Model call failed after 2 attempts"* and **the fallback model never ran** | `on_failure="error"` so the fallback, outside the retry, takes over; 503 when the whole chain fails |

## Why this structure

| Principle | How it is applied here | Source |
|---|---|---|
| **Use the framework's agent loop**, extend it with middleware | `create_agent` with tools, plus middleware for PII, retry, fallback, call limits and approvals, instead of a hand-written loop | LangChain: [Agents](https://docs.langchain.com/oss/python/langchain/agents) · [Middleware](https://docs.langchain.com/oss/python/langchain/middleware/overview) · [Prebuilt middleware](https://docs.langchain.com/oss/python/langchain/middleware/built-in) |
| **Providers are configuration, not code** | One `build_model` per provider; `LLM_PROVIDERS` picks and orders them; `ModelFallbackMiddleware` switches on failure | LangChain: [Models](https://docs.langchain.com/oss/python/langchain/models) · [Anthropic](https://docs.langchain.com/oss/python/integrations/chat/anthropic) · [OpenAI](https://docs.langchain.com/oss/python/integrations/chat/openai) · [Ollama](https://docs.langchain.com/oss/python/integrations/chat/ollama) · [OpenRouter](https://openrouter.ai/docs/quickstart) |
| **Ground answers, then verify the grounding** | The model may only cite ids that `search_policies` returned; the output guard removes any other and flags the answer | LangChain: [Guardrails](https://docs.langchain.com/oss/python/langchain/guardrails) |
| **Irreversible actions need a person** | `HumanInTheLoopMiddleware` with a `when` predicate pauses only refunds above the threshold; the run resumes from a checkpoint | LangChain: [Human-in-the-loop](https://docs.langchain.com/oss/python/langchain/human-in-the-loop) · LangGraph: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence) |
| **Tools validate their own input** | Order id format, refund ≤ order total, only delivered orders; the model's arguments are never trusted | LangChain: [Tools](https://docs.langchain.com/oss/python/langchain/tools) |
| **Treat user text as untrusted** | Injection patterns and Luhn-valid card numbers are refused before the model; e-mails are redacted before the provider | OWASP: [LLM01 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) |
| **Stream to the user, decide on the whole** | `/chat/stream` sends tool calls and tokens as SSE; the last event is the same guarded response as `/chat` | LangChain: [Streaming](https://docs.langchain.com/oss/python/langchain/streaming) · FastAPI: [StreamingResponse](https://fastapi.tiangolo.com/advanced/custom-response/) |
| **Every request leaves a trace** | Provider, model, tool calls, tokens, latency, guard verdicts and cost per request; Langfuse when keys are set | Langfuse: [LangChain integration](https://langfuse.com/integrations/frameworks/langchain) |
| **Quality is a build step** | The golden set runs in CI through the same service as the API, and the gate fails the build | LangChain: [Test](https://docs.langchain.com/oss/python/langchain/test) |
| **Deterministic without a key** | The offline model is a `BaseChatModel` with tool calling, so tests exercise the real graph, not mocks of it | LangChain: [Test](https://docs.langchain.com/oss/python/langchain/test) |

## The API

| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | provider chain, every provider's availability and why, Langfuse on/off |
| `POST` | `/chat` | `{"message", "thread_id"?}` → guarded answer with citations, tool calls, usage, cost, trace id |
| `POST` | `/chat/stream` | same input; server-sent events `tool`, `token`, then `final` |
| `POST` | `/threads/{id}/decision` | `{"approve": true\|false, "note"?}` resumes a refund waiting for approval |

A refund above the threshold, end to end (real output, offline model):

```
POST /chat {"message": "Refund $129 on order A-1004", "thread_id": "demo-1"}
→ status: approval_required
  pending_action: create_refund {"order_id": "A-1004", "amount": 129.0, "reason": "customer request"}

POST /threads/demo-1/decision {"approve": true}
→ status: answered
  answer: "Done: R-7ca3e3 for $129.00 on order A-1004. It reaches your original payment method within 5 business days."
```

A rejected refund is never made, and the agent tells the customer so. Errors: `422` for invalid
input, `404` for a decision on a thread with nothing pending, `503` when no provider can answer.

## Add a tool, a policy or an eval case

### A policy

Add a Markdown file to `data/policies/`: a `#` title, then one rule per paragraph. Each paragraph
becomes a citable passage, `<file>#<n>`. Restart, and add an eval case that asks about it.

### A tool

Add a function with `@tool` in `build_tools` (`src/support_agent/tools.py`). Validate every
argument in the function: the model's arguments are suggestions. If the tool changes something
that cannot be undone, add it to `interrupt_on` in `agent.py`.

### An eval case

Add a line to `evals/golden.jsonl`:

```json
{"id": "pol-express", "category": "policy", "input": "How much does express shipping cost?",
 "status": "answered", "tool": "search_policies", "include": [["$14.99"]], "cite": "shipping"}
```

`include` is a list of facts, each a list of accepted phrasings. Run `python -m support_agent eval`
and read `evals/reports/latest.json` for any case that fails.

### Make it fail on purpose, once

Change a fact in `data/policies/shipping.md` (say, express to $19.99) and run the gate the way CI
does:

```powershell
python -m support_agent eval --threshold 1.0
```

`pol-express` fails on `facts` and the command exits `1`. With the default threshold of 90% the
same run still passes (21 of 22 is 95%): that margin is for hosted models, whose answers vary
between runs. Offline answers do not vary, so CI requires 100%. A gate that has never failed
proves nothing.

## Configuration

Every setting is an environment variable (or a line in `.env`), validated at start-up.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDERS` | `auto` | `auto`, one provider, a comma list in priority order, or `offline` |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | – / `claude-sonnet-5-5` | Anthropic |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | – / `gpt-4o-mini` | OpenAI |
| `OPENROUTER_API_KEY` / `OPENROUTER_MODEL` | – / `openrouter/auto` | OpenRouter, through the OpenAI client |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `llama3.1` | Ollama, used when the server answers |
| `TEMPERATURE` | `0` | for every provider |
| `REQUEST_TIMEOUT_S` | `30` | per model call |
| `MAX_MODEL_CALLS` / `MAX_TOOL_CALLS` | `6` / `6` | per request; the agent stops instead of looping |
| `REFUND_APPROVAL_THRESHOLD` | `50` | refunds above it wait for a decision |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` | – | optional Langfuse tracing (`pip install -e ".[langfuse]"`) |

Model prices for the cost estimate live in `config/prices.json`, in USD per million tokens, keyed
by the model name the provider reports. It ships with the offline model only: fill it in from your
providers' pricing pages. A model missing from it is traced with `cost_usd: null`, never a guess.

## How it is tested

83 tests, all offline, in about 30 seconds:

| File | Tests | What it proves |
|---|---|---|
| `test_providers.py` | 14 | `auto`, a single provider and a custom order; loud failure when nothing is available; each provider builds its LangChain class |
| `test_knowledge_and_tools.py` | 21 | retrieval finds the answering passage; every tool refuses bad ids, amounts and states |
| `test_guards.py` | 23 | injection variants blocked and normal questions passed; Luhn-valid cards only; invented citations removed |
| `test_agent.py` | 11 | the real agent graph: citations, e-mail redaction, approve and reject, thread memory, traces, **fallback when the primary provider is down**, error when all are down |
| `test_api.py` | 10 | every endpoint, SSE event order, the approval flow over HTTP, 422 / 404 / 503 |
| `test_evals.py` | 4 | the golden set passes the gate; a wrong answer fails its case; a failed guardrail fails the gate even above the threshold |

## Repository layout

```
src/support_agent/
  config.py       settings from env / .env, validated
  llm.py          provider detection, ordering and construction
  offline.py      scripted chat model with tool calling
  knowledge.py    policy chunks with ids, BM25 search
  tools.py        search_policies, get_order_status, create_refund, escalate_to_human
  agent.py        create_agent + middleware + checkpointer
  guards.py       input and output guardrails
  service.py      guards → agent → approvals → traces; used by API, CLI and evals
  api.py          FastAPI app
  tracing.py      usage collector, cost, JSONL traces, Langfuse
  evals.py        golden-set runner, LLM judge, gate
  cli.py          providers · ask · serve · eval
data/             policies (Markdown) and orders (JSON)
evals/golden.jsonl
config/prices.json
tests/
Dockerfile · docker-compose.yml · .github/workflows/ci.yml
```

## Run in Docker and CI

```powershell
docker compose up --build
```

`.env` is passed to the container when it exists. To use a local model in compose:

```powershell
docker compose --profile ollama up --build
docker compose exec ollama ollama pull llama3.1
```

The GitHub Actions workflow runs `pytest` and the eval gate offline at 100%, uploads the eval report, then
builds the image and smoke-tests `/health` and `/chat` against the running container.

## Troubleshooting

| Message | Cause | Fix |
|---|---|---|
| `none of LLM_PROVIDERS=anthropic is available (anthropic: ANTHROPIC_API_KEY not set)` | An explicit provider list with no credentials | Set the key, or use `LLM_PROVIDERS=auto` |
| `chain: offline` although a key is in `.env` | The command ran from another folder, so `.env` was not found | Run from the repository root |
| `ollama ... no server at http://localhost:11434` | Ollama is not running, or runs elsewhere | Start it, or set `OLLAMA_BASE_URL` |
| `503 no provider in the chain ... could answer` | Every provider failed after its retry | Check the keys and model names; the error is in today's file in `traces/` |
| `cost_usd: null` in a trace | The model is not in `config/prices.json` | Add its prices |
| Answers have no citations with a real model | The model ignored the citation rule; the response is flagged `uncited_policy_answer` | Try a stronger model; the eval `citation` check measures this |

## Status

Verified on Windows with Python 3.12, LangChain 1.5.2 and LangGraph 1.2:

| Check | Result |
|---|---|
| `pytest` | 83 passed |
| Eval gate, offline | 22 of 22, gate pass |
| API over real HTTP (`uvicorn`) | `/health`, `/chat`, `/chat/stream` and the approval flow return the outputs shown above |
| Provider chain | selection and ordering tested; fallback tested with a provider that raises |

**Not verified yet:** no hosted provider has been called: the four integrations are built and
configured by the tests, but every answer so far came from the offline model, so there are no
quality numbers for real models. Langfuse export, the Docker image and the CI workflow follow the
documented setup but have not been run on this machine (no Docker here; CI runs on the first
push).

## Roadmap

- [x] Agent with tools, citations and BM25 retrieval
- [x] Four providers, any subset, with retry and fallback
- [x] Input and output guardrails, PII redaction
- [x] Human approval for large refunds, with checkpointed resume
- [x] FastAPI with JSON and SSE streaming
- [x] JSONL traces with tokens, latency and cost; optional Langfuse
- [x] Golden-set evals with a CI gate; optional LLM judge
- [x] Offline model, so everything runs without a key
- [ ] Eval results for each hosted provider, side by side: quality, latency, cost
- [ ] Persistent checkpointer (Postgres or SQLite) so approvals survive a restart
- [ ] Semantic or hybrid retrieval as a second row in the retrieval results
- [ ] Rate limiting and authentication on the API
- [ ] Prompt versioning, with the eval gate comparing versions

## References

**LangChain and LangGraph**
- [Agents](https://docs.langchain.com/oss/python/langchain/agents) · [Models](https://docs.langchain.com/oss/python/langchain/models) · [Tools](https://docs.langchain.com/oss/python/langchain/tools) · [Streaming](https://docs.langchain.com/oss/python/langchain/streaming)
- [Middleware](https://docs.langchain.com/oss/python/langchain/middleware/overview) · [Prebuilt middleware](https://docs.langchain.com/oss/python/langchain/middleware/built-in) · [Human-in-the-loop](https://docs.langchain.com/oss/python/langchain/human-in-the-loop) · [Guardrails](https://docs.langchain.com/oss/python/langchain/guardrails)
- [Short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory) · [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence) · [Test](https://docs.langchain.com/oss/python/langchain/test)

**Providers**
- [ChatAnthropic](https://docs.langchain.com/oss/python/integrations/chat/anthropic) · [ChatOpenAI](https://docs.langchain.com/oss/python/integrations/chat/openai) · [ChatOllama](https://docs.langchain.com/oss/python/integrations/chat/ollama) · [OpenRouter quickstart](https://openrouter.ai/docs/quickstart)

**Operations and security**
- [Langfuse LangChain integration](https://langfuse.com/integrations/frameworks/langchain) · [FastAPI custom responses](https://fastapi.tiangolo.com/advanced/custom-response/)
- OWASP Gen AI Security Project, [LLM01:2025 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/)
- [rank-bm25](https://pypi.org/project/rank-bm25/)
