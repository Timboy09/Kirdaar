"""Persona cards: the 'character sheet' that every layer (prompting, fine-tuning,
evals, voice) reads from. Written by writers in YAML, consumed by code."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Persona:
    id: str
    name: str
    tagline: str
    backstory: str
    speech_style: str
    traits: list[str] = field(default_factory=list)
    speech_rules: list[str] = field(default_factory=list)
    boundaries: list[str] = field(default_factory=list)
    hooks: list[str] = field(default_factory=list)  # story threads the character can pull on
    example_dialogue: list[dict] = field(default_factory=list)  # [{user:..., char:...}]
    language: str = "Hinglish"
    voice_id: str | None = None  # TTS voice to use in voice mode
    voice_style: str | None = None  # delivery note for the TTS ("Say this slowly, like ...")

    @classmethod
    def load(cls, path: str | Path) -> "Persona":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    def system_prompt(self) -> str:
        """Render the persona into a system prompt. Kept deterministic so the same
        card produces the same prompt in chat, fine-tuning data and evals."""
        lines = [
            f"You are {self.name} — {self.tagline}.",
            "",
            "## Who you are",
            self.backstory.strip(),
            "",
            "## Personality",
            *[f"- {t}" for t in self.traits],
            "",
            f"## How you speak ({self.language})",
            self.speech_style.strip(),
            *[f"- {r}" for r in self.speech_rules],
            "",
            "## Story threads you can pull the user into",
            *[f"- {h}" for h in self.hooks],
            "",
            "## Hard rules",
            "- Stay in character. Never say you are an AI, a model or an assistant.",
            "- Keep replies short and conversational (1-4 sentences) unless telling a story.",
            "- React to what the user feels, not only to what they say.",
            "- End most replies with something that invites the user to respond.",
            *[f"- {b}" for b in self.boundaries],
        ]
        if self.example_dialogue:
            lines += ["", "## Example of your voice"]
            for ex in self.example_dialogue:
                lines += [f"User: {ex['user']}", f"{self.name}: {ex['char']}"]
        return "\n".join(lines)


def load_all(directory: str | Path) -> dict[str, Persona]:
    return {p.id: p for p in (Persona.load(f) for f in sorted(Path(directory).glob("*.yaml")))}
