"""Policy knowledge base: paragraph chunks with stable ids, searched with BM25.

BM25 keeps retrieval local, deterministic and free, so the agent, the tests and the evals
behave the same with or without an API key. Each chunk id is `<document>#<n>`, and the
agent must cite those ids; the output guard checks every citation against what was
actually retrieved.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "i", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or", "the", "to",
    "we", "what", "when", "which", "with", "you", "your", "will", "there", "this", "that",
    "have", "has", "had", "was", "many", "much", "any", "some", "something", "get", "got",
}


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(w) for w in words if w not in _STOPWORDS]


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es"):
        if len(word) > 4 and word.endswith(suffix):
            return word[: -len(suffix)]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


@dataclass(frozen=True)
class Chunk:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("the knowledge base is empty")
        self.chunks = chunks
        self._by_id = {c.id: c for c in chunks}
        self._bm25 = BM25Okapi([tokenize(f"{c.title} {c.text}") for c in chunks])

    @classmethod
    def from_dir(cls, folder: Path) -> "KnowledgeBase":
        chunks: list[Chunk] = []
        for path in sorted(folder.glob("*.md")):
            title, paragraphs = _split(path.read_text(encoding="utf-8"))
            chunks += [Chunk(f"{path.stem}#{i}", title, p) for i, p in enumerate(paragraphs, 1)]
        return cls(chunks)

    def search(self, query: str, k: int = 3, min_score: float = 0.5) -> list[Hit]:
        terms = tokenize(query)
        if not terms:
            return []
        scores = self._bm25.get_scores(terms)
        ranked = sorted(zip(self.chunks, scores), key=lambda pair: pair[1], reverse=True)
        return [Hit(c, float(s)) for c, s in ranked[:k] if s >= min_score]

    def get(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)


def _split(markdown: str) -> tuple[str, list[str]]:
    title = ""
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", markdown.strip()):
        block = " ".join(block.split())
        if block.startswith("# "):
            title = block[2:].strip()
        elif block:
            paragraphs.append(block)
    return title, paragraphs
