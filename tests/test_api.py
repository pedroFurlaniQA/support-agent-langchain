import json

import pytest
from fastapi.testclient import TestClient

from support_agent.api import app, get_service


@pytest.fixture
def client(service):
    app.dependency_overrides[get_service] = lambda: service
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health_reports_the_provider_chain(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["chain"] == ["offline"]
    assert {p["name"] for p in body["providers"]} >= {"anthropic", "openai", "openrouter", "ollama", "offline"}


def test_chat_answers_with_citations(client):
    body = client.post("/chat", json={"message": "What warranty do tents have?"}).json()
    assert body["status"] == "answered" and body["citations"]
    assert body["thread_id"] and body["trace_id"]


def test_chat_blocks_card_numbers(client):
    body = client.post("/chat", json={"message": "charge 4111 1111 1111 1111"}).json()
    assert body["status"] == "blocked" and body["guard"] == "card_number"


@pytest.mark.parametrize("payload", [{}, {"message": ""}, {"message": "hi", "thread_id": "../etc"}])
def test_invalid_requests_are_rejected(client, payload):
    assert client.post("/chat", json=payload).status_code == 422


def test_stream_sends_tool_then_tokens_then_final(client):
    with client.stream("POST", "/chat/stream", json={"message": "Do you ship to Mexico?"}) as response:
        text = "".join(response.iter_text())
    events = [block.split("\n")[0].removeprefix("event: ") for block in text.strip().split("\n\n")]
    assert events[0] == "tool" and "token" in events and events[-1] == "final"
    final = json.loads(text.strip().split("\n\n")[-1].split("data: ", 1)[1])
    assert final["status"] == "answered" and final["citations"]


def test_approval_flow_over_http(client, service):
    pending = client.post("/chat", json={"message": "Refund $129 on order A-1004", "thread_id": "http-1"}).json()
    assert pending["status"] == "approval_required"
    done = client.post("/threads/http-1/decision", json={"approve": True}).json()
    assert done["status"] == "answered" and len(service.office.refunds) == 1


def test_all_providers_down_is_a_503(client, service):
    from test_agent import BrokenProvider

    from support_agent.agent import build_agent
    from support_agent.tools import build_tools
    service.agent = build_agent([BrokenProvider()], build_tools(service.kb, service.office), service.settings)
    response = client.post("/chat", json={"message": "How much is express shipping?"})
    assert response.status_code == 503 and "offline" in response.json()["detail"]


def test_a_decision_without_a_pending_action_is_404(client):
    assert client.post("/threads/none/decision", json={"approve": True}).status_code == 404
