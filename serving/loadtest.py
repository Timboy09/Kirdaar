"""Load-test an OpenAI-compatible endpoint with realistic roleplay traffic and
report the numbers that decide model/GPU choices:

  TTFT p50/p95   - how long before the user sees the character 'typing'
  ITL / tok/s    - streaming smoothness per user
  throughput     - total generated tokens/s across all users
  cost / 1k msgs - GPU $/hr converted into unit economics

    python serving/loadtest.py --url http://localhost:8000/v1 --model kirdaar \
        --concurrency 1 8 32 64 --requests 200 --gpu-usd-hr 1.2
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kirdaar.persona import load_all  # noqa: E402

USER_LINES = ["Kya haal hai?", "Tell me a story about your past", "Mujhe aaj bahut bura lag raha hai",
              "What happens next?", "Haha that's crazy, aur batao", "Are you real?"]


def make_prompt(personas, rng):
    p = rng.choice(list(personas.values()))
    history = []
    for _ in range(rng.randint(0, 8)):  # simulate mid-session history
        history += [{"role": "user", "content": rng.choice(USER_LINES)},
                    {"role": "assistant", "content": "Arre sun... " * rng.randint(5, 20)}]
    return [{"role": "system", "content": p.system_prompt()}, *history,
            {"role": "user", "content": rng.choice(USER_LINES)}]


async def one(client, url, model, messages, max_tokens):
    t0 = time.perf_counter()
    ttft, n_chunks = None, 0
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "temperature": 0.8, "stream_options": {"include_usage": True}}
    usage_tokens = None
    async with client.stream("POST", f"{url}/chat/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data:") or line.strip() == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage_tokens = d["usage"]["completion_tokens"]
            if d.get("choices") and d["choices"][0].get("delta", {}).get("content"):
                ttft = ttft or time.perf_counter() - t0
                n_chunks += 1
    total = time.perf_counter() - t0
    tokens = usage_tokens or n_chunks
    itl = (total - ttft) / max(tokens - 1, 1) if ttft else None
    return {"ttft": ttft, "total": total, "tokens": tokens, "itl": itl}


async def run_level(url, model, conc, n, max_tokens, personas, seed):
    rng = random.Random(seed)
    sem = asyncio.Semaphore(conc)
    async with httpx.AsyncClient(timeout=300) as client:
        async def task():
            async with sem:
                return await one(client, url, model, make_prompt(personas, rng), max_tokens)
        t0 = time.perf_counter()
        res = await asyncio.gather(*[task() for _ in range(n)], return_exceptions=True)
        wall = time.perf_counter() - t0
    ok = [r for r in res if isinstance(r, dict) and r["ttft"]]
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")
    tt = [r["ttft"] for r in ok]
    return {"concurrency": conc, "ok": len(ok), "errors": n - len(ok),
            "ttft_p50": q(tt, .5), "ttft_p95": q(tt, .95),
            "itl_ms": 1000 * statistics.mean(r["itl"] for r in ok if r["itl"]) if ok else float("nan"),
            "throughput_tok_s": sum(r["tokens"] for r in ok) / wall,
            "msgs_per_s": len(ok) / wall}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--requests", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=150)
    ap.add_argument("--gpu-usd-hr", type=float, default=1.0)
    ap.add_argument("--personas", default="personas")
    a = ap.parse_args()
    personas = load_all(a.personas)

    print(f"{'conc':>5} {'ok':>4} {'err':>4} {'TTFT p50':>9} {'TTFT p95':>9} {'ITL ms':>7} "
          f"{'tok/s':>8} {'$/1k msgs':>10}")
    for c in a.concurrency:
        r = asyncio.run(run_level(a.url, a.model, c, a.requests, a.max_tokens, personas, seed=c))
        cost = a.gpu_usd_hr / 3600 / r["msgs_per_s"] * 1000 if r["msgs_per_s"] else float("nan")
        print(f"{c:>5} {r['ok']:>4} {r['errors']:>4} {r['ttft_p50']:>9.3f} {r['ttft_p95']:>9.3f} "
              f"{r['itl_ms']:>7.1f} {r['throughput_tok_s']:>8.0f} {cost:>10.4f}")


if __name__ == "__main__":
    main()
