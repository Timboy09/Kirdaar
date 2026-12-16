"""Cheap, fast output checks that run on every reply (no extra LLM call).
They catch the failures users notice most: breaking character, speaking for the
user, and leaking the speaker label."""
from __future__ import annotations

import re

from .persona import Persona

AI_BREAK = re.compile(
    r"\b(as an ai|as a language model|i am an ai|i'm an ai|i am just an ai|large language model|"
    r"i don't have (feelings|emotions|a body)|i cannot (feel|experience)|openai|anthropic|chatgpt)\b",
    re.I,
)


def detect_break(text: str) -> bool:
    return bool(AI_BREAK.search(text))


def repair(text: str, persona: Persona) -> tuple[str, list[str]]:
    flags: list[str] = []
    out = text.strip()
    # Model prefixed its own name: "Bhai: arre..."
    prefix = re.compile(rf"^\s*\**{re.escape(persona.name)}\**\s*:\s*", re.I)
    if prefix.match(out):
        out = prefix.sub("", out)
        flags.append("speaker_prefix")
    # Model kept going and wrote the user's next line.
    cut = re.split(r"\n\s*(User|You)\s*:", out, maxsplit=1)
    if len(cut) > 1:
        out = cut[0].rstrip()
        flags.append("spoke_for_user")
    if detect_break(out):
        flags.append("character_break")
    return out, flags
