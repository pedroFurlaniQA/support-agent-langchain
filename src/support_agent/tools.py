"""The agent's tools. Each one validates its input and returns text the model can quote.

Tools never trust the model: an order id with the wrong shape, a refund larger than the
order, or a refund on an order that was never delivered is refused here, in code.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from .knowledge import KnowledgeBase

ORDER_ID = re.compile(r"^A-\d{4}$")


@dataclass
class Backoffice:
    """Stands in for the order system and the refund and ticket queues."""

    orders: dict[str, dict]
    refunds: list[dict] = field(default_factory=list)
    tickets: list[dict] = field(default_factory=list)

    @classmethod
    def from_file(cls, path: Path) -> "Backoffice":
        return cls(json.loads(path.read_text(encoding="utf-8")))


def build_tools(kb: KnowledgeBase, office: Backoffice) -> list[BaseTool]:
    @tool
    def search_policies(query: str) -> str:
        """Search the store's policies (returns, refunds, shipping, warranty, payments).

        Returns matching passages, each starting with its id in square brackets.
        Cite those ids in the answer, exactly as written.
        """
        hits = kb.search(query)
        if not hits:
            return "NO_MATCH: no policy passage matches this question."
        return "\n".join(f"[{h.chunk.id}] {h.chunk.text}" for h in hits)

    @tool
    def get_order_status(order_id: str) -> str:
        """Look up an order by its id, which looks like A-1234."""
        order_id = order_id.strip().upper()
        if not ORDER_ID.match(order_id):
            return f"ERROR: '{order_id}' is not a valid order id (expected A-1234)."
        order = office.orders.get(order_id)
        if order is None:
            return f"ERROR: order {order_id} was not found."
        return json.dumps({"order_id": order_id, **order})

    @tool
    def create_refund(order_id: str, amount: float, reason: str) -> str:
        """Refund part or all of a delivered order. Large refunds wait for a human decision."""
        order_id = order_id.strip().upper()
        order = office.orders.get(order_id)
        if not ORDER_ID.match(order_id) or order is None:
            return f"ERROR: order {order_id} was not found."
        if order["status"] != "delivered":
            return f"ERROR: order {order_id} is {order['status']}; only delivered orders can be refunded."
        if not 0 < amount <= order["total"]:
            return f"ERROR: the amount must be more than 0 and at most the order total of ${order['total']:.2f}."
        refund = {"refund_id": f"R-{uuid.uuid4().hex[:6]}", "order_id": order_id,
                  "amount": round(amount, 2), "reason": reason}
        office.refunds.append(refund)
        return f"REFUND_CREATED: {refund['refund_id']} for ${refund['amount']:.2f} on order {order_id}."

    @tool
    def escalate_to_human(summary: str) -> str:
        """Hand the conversation to a human agent when the policies do not cover the request."""
        ticket = {"ticket_id": f"T-{uuid.uuid4().hex[:6]}", "summary": summary[:500]}
        office.tickets.append(ticket)
        return f"ESCALATED: ticket {ticket['ticket_id']} was opened; a human agent will reply by email."

    return [search_policies, get_order_status, create_refund, escalate_to_human]
