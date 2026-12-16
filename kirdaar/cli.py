"""Chat with a character in the terminal.

    export LLM_BASE_URL=http://localhost:8000/v1   # vLLM / Ollama (:11434/v1) / any OpenAI-compatible API
    python -m kirdaar.cli --persona bhai --model qwen2.5-7b-instruct
"""
from __future__ import annotations

import argparse
import sys

from .engine import CharacterEngine
from .llm import OpenAICompatLLM
from .persona import load_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona", required=True)
    ap.add_argument("--personas", default="personas")
    ap.add_argument("--model", required=True)
    ap.add_argument("--user", default="local")
    ap.add_argument("--log", default="data/events.jsonl")
    a = ap.parse_args()

    persona = load_all(a.personas)[a.persona]
    engine = CharacterEngine(persona, OpenAICompatLLM(model=a.model), user_id=a.user, log_path=a.log)
    print(f"— {persona.name}: {persona.tagline} — (Ctrl+C to quit, /memory to inspect)\n")
    while True:
        try:
            msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not msg:
            continue
        if msg == "/memory":
            print("summary:", engine.memory.summary or "(none)")
            for f in engine.memory.facts:
                print(f"  [t{f.turn}] {f.text}")
            continue
        sys.stdout.write(f"{persona.name}: ")
        for chunk in engine.stream_reply(msg):
            sys.stdout.write(chunk)
            sys.stdout.flush()
        print("\n")


if __name__ == "__main__":
    main()
