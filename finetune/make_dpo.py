"""Build DPO preference pairs from YOUR model's own outputs (on-policy):
for each assistant turn in the SFT set, sample N replies from the SFT model given
the exact same context, score them with the judge, and keep (best, worst) when the
gap is large enough. This targets the mistakes your model actually makes.

    LLM_BASE_URL=http://localhost:8000/v1 python finetune/make_dpo.py \
        --policy kirdaar-sft --judge gpt-4o-mini --judge-base-url https://api.openai.com/v1 \
        --sft data/sft.jsonl --out data/dpo.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kirdaar.evals.judge import heuristics, judge  # noqa: E402
from kirdaar.llm import OpenAICompatLLM  # noqa: E402
from kirdaar.persona import load_all  # noqa: E402


def score(judge_llm, persona, context, reply) -> float:
    h = heuristics(reply, [m["content"] for m in context if m["role"] == "assistant"])
    if h["character_break"]:
        return 0.0
    js = judge(judge_llm, persona, context, reply,
               criteria=["in_character", "empathy", "human_likeness", "narrative_pull"])
    return sum(j.score for j in js) / len(js) - (0.5 if h["uses_list_format"] else 0) - h["repetition"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="model to sample from (served at LLM_BASE_URL)")
    ap.add_argument("--judge", required=True)
    ap.add_argument("--judge-base-url", default=None)
    ap.add_argument("--sft", default="data/sft.jsonl")
    ap.add_argument("--personas", default="personas")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--min-gap", type=float, default=1.0)
    ap.add_argument("--max-pairs", type=int, default=3000)
    ap.add_argument("--out", default="data/dpo.jsonl")
    a = ap.parse_args()

    personas = load_all(a.personas)
    policy = OpenAICompatLLM(model=a.policy, temperature=1.0)
    judge_llm = OpenAICompatLLM(model=a.judge, **({"base_url": a.judge_base_url} if a.judge_base_url else {}))
    rows = [json.loads(l) for l in open(a.sft, encoding="utf-8")]
    random.Random(0).shuffle(rows)

    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for row in rows:
            persona, msgs = personas[row["persona"]], row["messages"]
            # pick one assistant turn per conversation, past the opening, to cover mid-chat behaviour
            idxs = [i for i, m in enumerate(msgs) if m["role"] == "assistant" and i >= 2]
            if not idxs:
                continue
            i = random.choice(idxs)
            context = msgs[:i]
            cands = {policy.chat(context) for _ in range(a.samples)}
            scored = sorted(((score(judge_llm, persona, context[1:], c), c) for c in cands), reverse=True)
            if len(scored) >= 2 and scored[0][0] - scored[-1][0] >= a.min_gap:
                f.write(json.dumps({
                    "prompt": context,
                    "chosen": [{"role": "assistant", "content": scored[0][1]}],
                    "rejected": [{"role": "assistant", "content": scored[-1][1]}],
                }, ensure_ascii=False) + "\n")
                n += 1
                if n >= a.max_pairs:
                    break
    print(f"wrote {n} pairs -> {a.out}")


if __name__ == "__main__":
    main()
