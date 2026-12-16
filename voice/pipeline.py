"""Low-latency voice loop:  mic audio -> ASR -> LLM (streamed) -> sentence chunker -> TTS (streamed).

The latency users feel is time-to-first-audio (TTFA), not total generation time.
The trick is to never wait for the full reply: cut the token stream into speakable
chunks at sentence/clause boundaries and synthesise chunk 1 while the LLM is still
writing chunk 2.

    TTFA ≈ ASR finalisation + LLM TTFT + time to first chunk + TTS first-audio

Engines are pluggable. Good open-weight choices for Indian languages:
  ASR: faster-whisper (large-v3 / distil), AI4Bharat IndicConformer
  TTS: AI4Bharat Indic Parler-TTS, Kokoro (English, very fast), XTTS-v2 (cloning; check its licence)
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
    def synth(self, text: str, voice_id: str | None) -> bytes: ...


class FasterWhisperASR:
    def __init__(self, size: str = "large-v3", device: str = "cuda"):
        from faster_whisper import WhisperModel  # pip install faster-whisper
        self.model = WhisperModel(size, device=device, compute_type="float16" if device == "cuda" else "int8")

    def transcribe(self, audio_path: str) -> str:
        segments, _ = self.model.transcribe(audio_path, vad_filter=True, beam_size=1)
        return " ".join(s.text.strip() for s in segments)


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
        audio = tts.synth(chunk, engine.persona.voice_id)
        if i == 0:
            t.first_audio_s = time.perf_counter() - t0
        play(audio)
        t.chunks.append(chunk)
    t.total_s = time.perf_counter() - t0
    engine.log("voice_turn", asr_s=round(t.asr_s, 3), ttfa_s=round(t.first_audio_s, 3),
               total_s=round(t.total_s, 3), n_chunks=len(t.chunks))
    return t
