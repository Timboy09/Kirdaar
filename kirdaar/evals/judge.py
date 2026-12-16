"""LLM-as-judge scoring plus cheap heuristic metrics, and pairwise A/B comparison."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ..guards import detect_break
from ..llm import LLM
from ..persona import Persona
from .rubrics import JUDGE_TEMPLATE, RUBRICS


@dataclass
class Judgement:
    criterion: str
    score: int
    reasoning: str


def _parse(raw: str) -> tuple[int, str]:
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            return max(1, min(5, int(d["score"]))), str(d.get("reasoning", ""))
        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
            pass
    m = re.search(r"score\D*([1-5])", raw, re.I)
    return (int(m.group(1)), raw[:200]) if m else (0, f"unparseable: {raw[:120]}")


def judge(judge_llm: LLM, persona: Persona, conversation: list[dict], reply: str,
          facts: list[str] | None = None, criteria: list[str] | None = None) -> list[Judgement]:
    conv = "\n".join(f"{'User' if m['role'] == 'user' else persona.name}: {m['content']}"
                     for m in conversation[-10:])
    ctx = "FACTS THE USER SHARED EARLIER:\n" + "\n".join(f"- {f}" for f in facts) if facts else ""
    out = []
    for name in criteria or list(RUBRICS):
        if name == "memory" and not facts:
            continue
        prompt = JUDGE_TEMPLATE.format(persona=persona.system_prompt(), context=ctx,
                                       conversation=conv, reply=reply, name=name, rubric=RUBRICS[name])
        score, why = _parse(judge_llm.chat([{"role": "user", "content": prompt}], temperature=0.0))
        out.append(Judgement(name, score, why))
    return out


def heuristics(reply: str, previous_replies: list[str]) -> dict:
    """Free signals, computed on every reply in production."""
    words = reply.split()

    def trigrams(t: str) -> set:
        w = t.lower().split()
        return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}

    cur = trigrams(reply)
    overlap = max((len(cur & trigrams(p)) / max(len(cur), 1) for p in previous_replies), default=0.0)
    first = lambda t: " ".join(t.lower().split()[:2])
    return {
        "words": len(words),
        "character_break": detect_break(reply),
        "ends_with_hook": reply.rstrip().endswith("?"),
        "uses_list_format": bool(re.search(r"^\s*([-*]|\d+\.)\s", reply, re.M)),
        "repetition": round(overlap, 3),
        "repeated_opener": any(first(reply) == first(p) for p in previous_replies[-3:]),
    }


PAIRWISE = """Two replies from the character {name} to the same conversation.
Which would make a user more likely to keep chatting, while staying in character?

CONVERSATION:
{conversation}

REPLY A:
{a}

REPLY B:
{b}

Answer JSON only: {{"winner": "A" | "B" | "tie", "reason": "<one sentence>"}}"""


def pairwise(judge_llm: LLM, persona: Persona, conversation: list[dict], a: str, b: str) -> str:
    """Runs both orders to cancel position bias. Returns 'A', 'B' or 'tie'."""
    conv = "\n".join(f"{m['role']}: {m['content']}" for m in conversation[-8:])

    def ask(x, y):
        raw = judge_llm.chat([{"role": "user", "content": PAIRWISE.format(
            name=persona.name, conversation=conv, a=x, b=y)}], temperature=0.0)
        m = re.search(r'"winner"\s*:\s*"(A|B|tie)"', raw)
        return m.group(1) if m else "tie"

    first, second = ask(a, b), ask(b, a)
    second = {"A": "B", "B": "A"}.get(second, "tie")  # map back to original labels
    return first if first == second else "tie"
