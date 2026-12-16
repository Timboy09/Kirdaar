"""Low-latency voice loop:  mic audio -> ASR -> LLM (streamed) -> sentence chunker -> TTS (streamed).

The latency users feel is time-to-first-audio (TTFA), not total generation time.
The trick is to never wait for the full reply: cut the token stream into speakable
chunks at sentence/clause boundaries and synthesise chunk 1 while the LLM is still
writing chunk 2.

    TTFA ≈ ASR finalisation + LLM TTFT + time to first chunk + TTS first-audio

Engines are pluggable. Good open-weight choices for Indian languages:
  ASR: faster-whisper (large-v3 / distil), AI4Bharat IndicConformer
  TTS: AI4Bharat Indic Parler-TTS, Kokoro (English, very fast), XTTS-v2 (cloning; check its licence)
Shipped default (CineMachine): GeminiTTS below, with the persona's voice_id and voice_style.
"""
from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Protocol

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kirdaar.engine import CharacterEngine  # noqa: E402

# Sentence ends (incl. Devanagari danda '।'), or a clause break once the chunk is long enough.
HARD = re.compile(r"([.!?।]+[\"')\]]*)(\s+|$)")
SOFT = re.compile(r"([,;:—–-])(\s+)")


def chunk_for_tts(tokens: Iterable[str], min_chars: int = 12, soft_after: int = 60) -> Iterator[str]:
    """Turn a token stream into speakable chunks as early as possible.
    First chunk is allowed to be short so audio starts fast; stage directions in
    *asterisks* are dropped (they are narration, not speech)."""
    buf = ""
    for tok in tokens:
        buf += tok
        while True:
            m = HARD.search(buf)
            if m and m.end(1) >= min_chars:
                cut = m.end()
            elif len(buf) >= soft_after and (s := SOFT.search(buf, soft_after // 2)):
                cut = s.end()
            else:
                break
            piece, buf = buf[:cut], buf[cut:]
            if (clean := _speakable(piece)):
                yield clean
    if (clean := _speakable(buf)):
        yield clean


def _speakable(text: str) -> str:
    text = re.sub(r"\*[^*]*\*", " ", text)  # drop *narration*
    return re.sub(r"\s+", " ", text).strip()


class ASR(Protocol):
    def transcribe(self, audio_path: str) -> str: ...


class TTS(Protocol):
    def synth(self, text: str, voice_id: str | None, style: str | None = None) -> bytes: ...


class FasterWhisperASR:
    def __init__(self, size: str = "large-v3", device: str = "cuda"):
        from faster_whisper import WhisperModel  # pip install faster-whisper
        self.model = WhisperModel(size, device=device, compute_type="float16" if device == "cuda" else "int8")

    def transcribe(self, audio_path: str) -> str:
        segments, _ = self.model.transcribe(audio_path, vad_filter=True, beam_size=1)
        return " ".join(s.text.strip() for s in segments)


# ---------- Gemini TTS: the voice CineMachine ships with (locked, listener-approved) ----------
# Model order matters. The 3.1 and 2.5 voices take "<style>: <line>" and *perform* the style.
# The 3.8 Lite voice reads that same note aloud ("Say this slowly in a deep...") and garbles
# Roman-script Hinglish, so it is a last resort and gets the note and the line as separate,
# labelled sections. Found by transcribing every model's output (see docs/VOICE.md).
GEMINI_TTS_MODELS = ["gemini-3.1-flash-tts-preview", "gemini-2.5-flash-preview-tts", "gemini-3.8-flash-lite-tts"]
RETRYABLE = {429, 500, 503, 504}


def gemini_tts_prompt(model: str, text: str, style: str | None) -> str:
    if not style:
        return text
    if "3.8" not in model:
        return f"{style}: {text}"
    return (f"### DIRECTOR'S NOTES (never read aloud)\n{style}.\n"
            "Speak the transcript exactly as written, in natural Hinglish. Do not translate or add words.\n\n"
            f"### TRANSCRIPT\n{text}")


def pcm_to_wav(pcm: bytes, rate: int = 24000) -> bytes:
    import struct
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " +
            struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", len(pcm)) + pcm)


class GeminiTTS:
    """Gemini text-to-speech with model fallback. Needs GEMINI_API_KEY (kept server-side)."""

    BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key: str | None = None, models: list[str] | None = None, post=None):
        import os
        self.key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.models = models or (os.environ.get("TTS_MODELS", "").split(",") if os.environ.get("TTS_MODELS") else GEMINI_TTS_MODELS)
        self._post = post or self._httpx_post
        self.last_model: str | None = None

    def _httpx_post(self, url: str, body: dict) -> tuple[int, dict]:
        import httpx
        r = httpx.post(url, json=body, headers={"x-goog-api-key": self.key}, timeout=60)
        return r.status_code, (r.json() if r.headers.get("content-type", "").startswith("application/json") else {})

    def synth(self, text: str, voice_id: str | None, style: str | None = None) -> bytes:
        import base64
        last = None
        for m in self.models:
            body = {"contents": [{"parts": [{"text": gemini_tts_prompt(m, text, style)}]}],
                    "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {
                        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice_id or "Puck"}}}}}
            status, data = self._post(f"{self.BASE}/{m}:generateContent", body)
            if status == 200:
                part = next(p["inlineData"] for p in data["candidates"][0]["content"]["parts"] if "inlineData" in p)
                raw, mime = base64.b64decode(part["data"]), part.get("mimeType", "")
                self.last_model = m
                if "wav" in mime.lower():
                    return raw
                rate = int(re.search(r"rate=(\d+)", mime).group(1)) if "rate=" in mime else 24000
                return pcm_to_wav(raw, rate)
            last = status
            if status not in RETRYABLE:
                break
        raise RuntimeError(f"All TTS models failed (last status {last})")


@dataclass
class TurnTiming:
    asr_s: float = 0.0
    first_chunk_s: float = 0.0
    first_audio_s: float = 0.0
    total_s: float = 0.0
    chunks: list[str] = field(default_factory=list)


def voice_turn(engine: CharacterEngine, asr: ASR, tts: TTS, audio_path: str, play) -> TurnTiming:
    """One push-to-talk turn. `play(bytes)` should queue audio without blocking."""
    t = TurnTiming()
    t0 = time.perf_counter()
    text = asr.transcribe(audio_path)
    t.asr_s = time.perf_counter() - t0
    for i, chunk in enumerate(chunk_for_tts(engine.stream_reply(text))):
        if i == 0:
            t.first_chunk_s = time.perf_counter() - t0
        audio = tts.synth(chunk, engine.persona.voice_id, engine.persona.voice_style)
        if i == 0:
            t.first_audio_s = time.perf_counter() - t0
        play(audio)
        t.chunks.append(chunk)
    t.total_s = time.perf_counter() - t0
    engine.log("voice_turn", asr_s=round(t.asr_s, 3), ttfa_s=round(t.first_audio_s, 3),
               total_s=round(t.total_s, 3), n_chunks=len(t.chunks))
    return t
