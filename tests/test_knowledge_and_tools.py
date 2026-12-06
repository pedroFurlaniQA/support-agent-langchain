import json

import pytest

from support_agent.knowledge import KnowledgeBase, tokenize
from support_agent.tools import Backoffice, build_tools


@pytest.fixture
def kb(settings):
    return KnowledgeBase.from_dir(settings.data_dir / "policies")


@pytest.fixture
def office(settings):
    return Backoffice.from_file(settings.data_dir / "orders.json")


@pytest.fixture
def tools(kb, office):
    return {t.name: t for t in build_tools(kb, office)}


def test_chunks_have_stable_document_ids(kb):
    assert kb.get("returns#1").text.startswith("Items can be returned within 30 days")
    assert all("#" in c.id for c in kb.chunks)


@pytest.mark.parametrize("question, expected", [
    ("How many days do I have to return something?", "returns#1"),
    ("How much does express shipping cost?", "shipping#2"),
    ("Can I pay with cryptocurrency?", "payments#1"),
])
def test_search_puts_the_answering_passage_in_the_top_two(kb, question, expected):
    assert expected in [h.chunk.id for h in kb.search(question)[:2]]


def test_plural_and_singular_match():
    assert tokenize("days") == tokenize("day")


def test_search_with_only_stopwords_returns_nothing(kb):
    assert kb.search("what is the") == []


def test_policy_search_returns_citable_passages(tools):
    out = tools["search_policies"].invoke({"query": "free shipping minimum"})
    assert out.startswith("[shipping#")


def test_policy_search_says_when_nothing_matches(tools):
    assert tools["search_policies"].invoke({"query": "bicycles"}).startswith("NO_MATCH")


@pytest.mark.parametrize("order_id, expected", [
    ("A-1002", "in_transit"), ("a-1002", "in_transit"), ("A-99", "not a valid order id"),
    ("A-9999", "not found"), ("1002; drop table", "not a valid order id"),
])
def test_order_lookup_validates_the_id(tools, order_id, expected):
    assert expected in tools["get_order_status"].invoke({"order_id": order_id})


def test_order_lookup_returns_json(tools):
    assert json.loads(tools["get_order_status"].invoke({"order_id": "A-1001"}))["status"] == "delivered"


@pytest.mark.parametrize("order_id, amount, expected", [
    ("A-1005", 10, "only delivered orders"),
    ("A-1003", 10, "only delivered orders"),
    ("A-1001", 0, "more than 0"),
    ("A-1001", 42.51, "at most the order total"),
    ("A-0000", 5, "not found"),
])
def test_refunds_are_validated_in_code(tools, office, order_id, amount, expected):
    out = tools["create_refund"].invoke({"order_id": order_id, "amount": amount, "reason": "test"})
    assert expected in out
    assert office.refunds == []


def test_a_valid_refund_is_recorded(tools, office):
    out = tools["create_refund"].invoke({"order_id": "A-1001", "amount": 42.50, "reason": "test"})
    assert out.startswith("REFUND_CREATED")
    assert office.refunds[0]["amount"] == 42.50


def test_escalation_opens_a_ticket(tools, office):
    assert "ticket" in tools["escalate_to_human"].invoke({"summary": "customer wants a call"})
    assert len(office.tickets) == 1
