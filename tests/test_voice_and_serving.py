import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from kirdaar.engine import CharacterEngine
from kirdaar.llm import OpenAICompatLLM, ScriptedLLM
from kirdaar.memory import Memory
from kirdaar.persona import load_all

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice.pipeline import GEMINI_TTS_MODELS, GeminiTTS, chunk_for_tts, gemini_tts_prompt, voice_turn  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PERSONAS = load_all(ROOT / "personas")


def test_chunker_cuts_early_and_drops_narration():
    text = "*He laughs.* Arre bhatija, sun. Apun ka time alag tha. Kya bolta tu?"
    chunks = list(chunk_for_tts(list(text)))  # character-by-character token stream
    assert chunks[0] == "Arre bhatija, sun."
    assert chunks[-1] == "Kya bolta tu?"
    assert all("*" not in c for c in chunks)


def test_chunker_hindi_danda_and_soft_break():
    assert list(chunk_for_tts(["नमस्ते बेटा, कैसे हो।", " ठीक?"])) == ["नमस्ते बेटा, कैसे हो।", "ठीक?"]
    long = "word " * 20 + ", more words here"
    assert len(list(chunk_for_tts([long]))) == 2


def test_voice_turn_timings():
    class A:
        def transcribe(self, p): return "Kya haal hai?"

    class T:
        def synth(self, text, voice, style=None): return text.encode()

    played = []
    llm = ScriptedLLM(lambda m: "Badhiya hai bhatija. Tu bata, chai piyega?")
    eng = CharacterEngine(PERSONAS["bhai"], llm, memory=Memory(llm=None))
    t = voice_turn(eng, A(), T(), "x.wav", played.append)
    assert t.chunks == ["Badhiya hai bhatija.", "Tu bata, chai piyega?"]
    assert 0 <= t.first_audio_s <= t.total_s and len(played) == 2


class FakeOpenAI(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        words = ["Arre", " bhatija,", " kya", " haal?"]
        if not body.get("stream"):
            out = json.dumps({"choices": [{"message": {"content": "".join(words)}}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
            return
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        for w in words:
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': w}}]})}\n\n".encode())
        self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': 4}})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def _server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def test_openai_client_against_fake_server():
    srv, url = _server()
    try:
        llm = OpenAICompatLLM(model="m", base_url=url)
        assert llm.chat([{"role": "user", "content": "hi"}]) == "Arre bhatija, kya haal?"
        assert "".join(llm.stream([{"role": "user", "content": "hi"}])) == "Arre bhatija, kya haal?"
    finally:
        srv.shutdown()


def test_loadtest_runs_against_fake_server():
    srv, url = _server()
    try:
        out = subprocess.run([sys.executable, "serving/loadtest.py", "--url", url, "--model", "m",
                              "--concurrency", "1", "4", "--requests", "8"],
                             cwd=ROOT, capture_output=True, text=True, timeout=60,
                             env={**os.environ, "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})
        assert out.returncode == 0, out.stderr
        lines = out.stdout.strip().splitlines()
        assert len(lines) == 3 and lines[1].split()[1] == "8" and lines[1].split()[2] == "0"
    finally:
        srv.shutdown()


def test_gemini_tts_prompt_and_model_order():
    style, line = "Say this slowly, like an old don", "Aa bhatija, baith."
    # the voices that perform the style come first; the one that reads it aloud is last
    assert GEMINI_TTS_MODELS[-1] == "gemini-3.8-flash-lite-tts"
    assert gemini_tts_prompt("gemini-3.1-flash-tts-preview", line, style) == f"{style}: {line}"
    p38 = gemini_tts_prompt("gemini-3.8-flash-lite-tts", line, style)
    assert p38.endswith(f"### TRANSCRIPT\n{line}") and "never read aloud" in p38
    assert gemini_tts_prompt("any", line, None) == line


def test_gemini_tts_falls_back_on_overload():
    import base64
    calls = []

    def post(url, body):
        calls.append(url.split("/")[-1].split(":")[0])
        if len(calls) == 1:
            return 503, {}
        audio = base64.b64encode(b"\x00\x01" * 10).decode()
        return 200, {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "audio/L16;rate=24000", "data": audio}}]}}]}

    tts = GeminiTTS(api_key="test", post=post)
    wav = tts.synth("Bol, kya hua?", PERSONAS["bhai"].voice_id, PERSONAS["bhai"].voice_style)
    assert calls == GEMINI_TTS_MODELS[:2] and tts.last_model == GEMINI_TTS_MODELS[1]
    assert wav[:4] == b"RIFF" and len(wav) == 44 + 20


def test_every_persona_has_a_voice_and_style():
    for p in PERSONAS.values():
        assert p.voice_id and p.voice_style and p.voice_style.startswith("Say this")
