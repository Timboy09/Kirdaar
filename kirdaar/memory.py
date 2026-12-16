"""Three-tier memory so characters 'remember you':

1. Working memory  - the last N turns, verbatim.
2. Rolling summary - older turns compressed into a running story-so-far.
3. Long-term facts - atomic facts about the user ("sister's wedding is in March"),
   extracted by the LLM, embedded, and retrieved by similarity to the current message.

The embedder is pluggable. HashingEmbedder has zero dependencies (good for tests
and CPU demos); swap in sentence-transformers / bge-m3 for production quality.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field

from .llm import LLM


class HashingEmbedder:
    """Bag-of-words hashing trick. Crude but deterministic and dependency-free."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def __call__(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in re.findall(r"\w+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class Fact:
    text: str
    turn: int
    vector: list[float]


FACT_PROMPT = """Extract durable facts about the USER from this exchange: names, relationships,
plans, dates, preferences, fears, goals. Ignore small talk. Return JSON:
{"facts": ["...", "..."]}  (empty list if none).

USER: {user}
CHARACTER: {char}"""

SUMMARY_PROMPT = """Update the running summary of this roleplay. Keep it under 120 words,
third person, focused on what happened, the user's emotional state, and open story threads.

Current summary: {summary}

New turns:
{turns}"""


@dataclass
class Memory:
    llm: LLM | None = None
    embed: callable = field(default_factory=HashingEmbedder)
    window: int = 12  # messages kept verbatim
    top_k: int = 4
    turns: list[dict] = field(default_factory=list)
    summary: str = ""
    facts: list[Fact] = field(default_factory=list)
    _turn_no: int = 0

    def add_exchange(self, user: str, char: str) -> None:
        self._turn_no += 1
        self.turns += [{"role": "user", "content": user}, {"role": "assistant", "content": char}]
        if self.llm:
            self._extract_facts(user, char)
            if len(self.turns) > self.window:
                self._compress()

    def _extract_facts(self, user: str, char: str) -> None:
        raw = self.llm.chat(
            [{"role": "user", "content": FACT_PROMPT.replace("{user}", user).replace("{char}", char)}],
            temperature=0.0,
        )
        for text in parse_json_list(raw, "facts"):
            if not any(f.text.lower() == text.lower() for f in self.facts):
                self.facts.append(Fact(text, self._turn_no, self.embed(text)))

    def _compress(self) -> None:
        overflow = self.turns[: len(self.turns) - self.window]
        self.turns = self.turns[len(overflow):]
        turns_txt = "\n".join(f"{m['role']}: {m['content']}" for m in overflow)
        self.summary = self.llm.chat(
            [{"role": "user", "content": SUMMARY_PROMPT.format(summary=self.summary or "(none)", turns=turns_txt)}],
            temperature=0.2,
        ).strip()

    def recall(self, query: str) -> list[str]:
        if not self.facts:
            return []
        q = self.embed(query)
        ranked = sorted(self.facts, key=lambda f: cosine(q, f.vector), reverse=True)
        return [f.text for f in ranked[: self.top_k]]

    def context_block(self, query: str) -> str:
        parts = []
        if self.summary:
            parts.append(f"## Story so far\n{self.summary}")
        recalled = self.recall(query)
        if recalled:
            parts.append("## What you remember about the user\n" + "\n".join(f"- {r}" for r in recalled))
        return "\n\n".join(parts)


def parse_json_list(raw: str, key: str) -> list[str]:
    """Models wrap JSON in prose or code fences; be forgiving."""
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return []
    try:
        items = json.loads(match.group(0)).get(key, [])
    except json.JSONDecodeError:
        return []
    return [str(i).strip() for i in items if str(i).strip()]
