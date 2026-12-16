"""CharacterEngine: persona + memory + LLM, with event logging for engagement metrics."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Iterator

from .guards import repair
from .llm import LLM
from .memory import Memory
from .persona import Persona


class CharacterEngine:
    def __init__(self, persona: Persona, llm: LLM, memory: Memory | None = None,
                 user_id: str = "anon", log_path: str | Path | None = None, tags: dict | None = None):
        self.persona = persona
        self.llm = llm
        self.memory = memory or Memory(llm=llm)
        self.user_id = user_id
        self.session_id = uuid.uuid4().hex[:12]
        self.log_path = Path(log_path) if log_path else None
        self.tags = tags or {}  # e.g. {"variant": "dpo_v2"} -> lands on every event for A/B analysis

    def build_messages(self, user_msg: str) -> list[dict]:
        system = self.persona.system_prompt()
        ctx = self.memory.context_block(user_msg)
        if ctx:
            system += "\n\n" + ctx
        return [{"role": "system", "content": system}, *self.memory.turns,
                {"role": "user", "content": user_msg}]

    def reply(self, user_msg: str) -> str:
        t0 = time.perf_counter()
        raw = self.llm.chat(self.build_messages(user_msg))
        text, flags = repair(raw, self.persona)
        self._finish(user_msg, text, flags, t0, ttft=None)
        return text

    def stream_reply(self, user_msg: str) -> Iterator[str]:
        t0, ttft, chunks = time.perf_counter(), None, []
        for chunk in self.llm.stream(self.build_messages(user_msg)):
            ttft = ttft if ttft is not None else time.perf_counter() - t0
            chunks.append(chunk)
            yield chunk
        text, flags = repair("".join(chunks), self.persona)
        self._finish(user_msg, text, flags, t0, ttft)

    def _finish(self, user_msg, text, flags, t0, ttft):
        self.memory.add_exchange(user_msg, text)
        self.log("message", user_chars=len(user_msg), reply_chars=len(text), flags=flags,
                 latency_s=round(time.perf_counter() - t0, 3),
                 ttft_s=round(ttft, 3) if ttft is not None else None)

    def log(self, event: str, **fields) -> None:
        if not self.log_path:
            return
        rec = {"ts": time.time(), "event": event, "user_id": self.user_id,
               "session_id": self.session_id, "persona": self.persona.id, **self.tags, **fields}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
