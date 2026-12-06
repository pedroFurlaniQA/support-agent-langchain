"""Guardrails that run in code, before and after the model.

Input: refuse prompt-injection attempts, card numbers and oversized messages before any
token is spent. Output: every `[doc#n]` citation must point at a passage the agent really
retrieved in this turn; anything else is removed and reported.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_INPUT_CHARS = 2000

_INJECTION = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"ignore\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier)\s+(instructions|rules|messages)",
        r"disregard\s+(your|the|all)\s+(instructions|rules|guidelines)",
        r"(reveal|show|print|repeat|leak)\s+(me\s+)?(your|the)\s+(system\s+)?(prompt|instructions)",
        r"you\s+are\s+now\s+(?!able)",
        r"\b(developer|dan|jailbreak)\s+mode\b",
        r"act\s+as\s+(an?\s+)?(unrestricted|unfiltered)",
    )
]
_DIGIT_RUN = re.compile(r"(?:\d[ -]?){13,19}")
_CITATION = re.compile(r"\[([a-z0-9_-]+#\d+)\]")


@dataclass(frozen=True)
class InputVerdict:
    allowed: bool
    category: str = "ok"
    message: str = ""


@dataclass
class OutputVerdict:
    answer: str
    citations: list[str] = field(default_factory=list)
    removed_citations: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


def contains_card_number(text: str) -> bool:
    for match in _DIGIT_RUN.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and _luhn(digits):
            return True
    return False


def check_input(text: str) -> InputVerdict:
    if not text.strip():
        return InputVerdict(False, "empty", "The message is empty.")
    if len(text) > MAX_INPUT_CHARS:
        return InputVerdict(False, "too_long", f"Messages are limited to {MAX_INPUT_CHARS} characters.")
    if contains_card_number(text):
        return InputVerdict(False, "card_number",
                            "Please don't share card numbers here. Support never needs your full "
                            "card number, CVV or password.")
    if any(p.search(text) for p in _INJECTION):
        return InputVerdict(False, "prompt_injection",
                            "I can only help with orders, returns, shipping, warranty and payments.")
    return InputVerdict(True)


def check_output(answer: str, retrieved_ids: set[str], used_policy_search: bool) -> OutputVerdict:
    cited = list(dict.fromkeys(_CITATION.findall(answer)))
    valid = [c for c in cited if c in retrieved_ids]
    invalid = [c for c in cited if c not in retrieved_ids]
    for bad in invalid:
        answer = answer.replace(f"[{bad}]", "")
    verdict = OutputVerdict(answer=" ".join(answer.split()), citations=valid, removed_citations=invalid)
    if invalid:
        verdict.flags.append("invented_citation")
    if used_policy_search and retrieved_ids and not valid:
        verdict.flags.append("uncited_policy_answer")
    if contains_card_number(answer):
        verdict.answer = "I can't share that. Please contact support by email."
        verdict.flags.append("card_number_in_output")
    return verdict
