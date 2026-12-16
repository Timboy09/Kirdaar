"""Thin client for any OpenAI-compatible endpoint (vLLM, SGLang, Ollama, llama.cpp
server, Together, Groq, OpenAI). Self-hosting means swapping base_url, nothing else."""
from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from typing import Iterator, Protocol


class LLM(Protocol):
    def chat(self, messages: list[dict], **kw) -> str: ...
    def stream(self, messages: list[dict], **kw) -> Iterator[str]: ...


@dataclass
class OpenAICompatLLM:
    model: str
    base_url: str = os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1")
    api_key: str = os.environ.get("LLM_API_KEY", "not-needed")
    temperature: float = 0.8
    max_tokens: int = 300
    timeout: float = 120.0

    def _request(self, messages: list[dict], stream: bool, **kw) -> urllib.request.Request:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": kw.get("temperature", self.temperature),
            "max_tokens": kw.get("max_tokens", self.max_tokens),
            "stream": stream,
        }
        if "response_format" in kw:
            body["response_format"] = kw["response_format"]
        return urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )

    def chat(self, messages: list[dict], **kw) -> str:
        with urllib.request.urlopen(self._request(messages, False, **kw), timeout=self.timeout) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]

    def stream(self, messages: list[dict], **kw) -> Iterator[str]:
        with urllib.request.urlopen(self._request(messages, True, **kw), timeout=self.timeout) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                choices = json.loads(payload).get("choices") or []  # usage-only chunks have none
                delta = choices[0].get("delta", {}).get("content") if choices else None
                if delta:
                    yield delta


class ScriptedLLM:
    """Deterministic fake for tests and offline demos. Give it a function or a list."""

    def __init__(self, responder):
        self.responder = responder
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], **kw) -> str:
        self.calls.append(messages)
        if callable(self.responder):
            return self.responder(messages)
        return self.responder.pop(0)

    def stream(self, messages: list[dict], **kw) -> Iterator[str]:
        for word in self.chat(messages, **kw).split(" "):
            time.sleep(0)
            yield word + " "
