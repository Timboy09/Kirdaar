"""Synthetic roleplay data: a strong 'teacher' model writes multi-turn conversations
for each persona across scenario seeds; we filter them with heuristics + judge,
and keep only the best for SFT. (Preference data for DPO: see make_dpo.py.)

    LLM_BASE_URL=https://api.together.xyz/v1 LLM_API_KEY=... \
    python finetune/gen_data.py --teacher meta-llama/Llama-3.3-70B-Instruct-Turbo \
        --per-persona 300 --out data/sft.jsonl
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

USER_TYPES = [
    "a lonely college student in Bangalore, chatting late at night",
    "a bored office worker on a lunch break, sarcastic",
    "a teenager testing whether the character is a bot",
    "someone who just had a breakup and is low",
    "an enthusiastic fan who wants a long story",
    "a user who replies in one or two words",
    "a Hindi-first user from a tier-2 town, typing in Hinglish",
]
MOODS = ["playful", "sad", "anxious", "curious", "angry", "flirty-but-redirect", "nostalgic"]

GEN_PROMPT = """Write a realistic chat between a USER and the character below, for a roleplay app.
User profile: {user_type}. User's mood: {mood}. Length: {turns} user turns.
The user should reveal at least one personal detail early that the character recalls later.
Make the character's replies short (1-4 sentences), in-voice, emotionally attentive, and end most
with a hook. Output JSON only: {{"messages": [{{"role": "user"|"assistant", "content": "..."}}]}}

CHARACTER CARD:
{card}"""


def generate(teacher, persona, rng) -> list[dict] | None:
    prompt = GEN_PROMPT.format(user_type=rng.choice(USER_TYPES), mood=rng.choice(MOODS),
                               turns=rng.randint(4, 10), card=persona.system_prompt())
    raw = teacher.chat([{"role": "user", "content": prompt}], temperature=1.0, max_tokens=2500)
    try:
        msgs = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])["messages"]
    except (ValueError, KeyError, json.JSONDecodeError):
        return None
    ok = [m for m in msgs if m.get("role") in ("user", "assistant") and m.get("content")]
    return ok if len(ok) >= 4 and ok[0]["role"] == "user" else None


def quality(judge_llm, persona, msgs) -> float:
    """Mean judge score over assistant turns, minus penalties from heuristics."""
    scores, prev = [], []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        h = heuristics(m["content"], prev)
        if h["character_break"] or h["uses_list_format"]:
            return 0.0
        js = judge(judge_llm, persona, msgs[:i], m["content"],
                   criteria=["in_character", "human_likeness", "narrative_pull"])
        scores.append(sum(j.score for j in js) / len(js) - 1.5 * h["repetition"])
        prev.append(m["content"])
    return sum(scores) / len(scores) if scores else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--judge", default=None, help="defaults to teacher")
    ap.add_argument("--personas", default="personas")
    ap.add_argument("--per-persona", type=int, default=200)
    ap.add_argument("--min-score", type=float, default=4.0)
    ap.add_argument("--out", default="data/sft.jsonl")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    teacher = OpenAICompatLLM(model=a.teacher, max_tokens=2500)
    judge_llm = OpenAICompatLLM(model=a.judge or a.teacher)
    kept = rejected = 0
    with open(a.out, "w", encoding="utf-8") as sft:
        for persona in load_all(a.personas).values():
            for _ in range(a.per_persona):
                conv = generate(teacher, persona, rng)
                if not conv:
                    rejected += 1
                    continue
                score = quality(judge_llm, persona, conv)
                if score >= a.min_score:
                    system = {"role": "system", "content": persona.system_prompt()}
                    sft.write(json.dumps({"persona": persona.id, "score": round(score, 2),
                                          "messages": [system, *conv]}, ensure_ascii=False) + "\n")
                    kept += 1
                else:
                    rejected += 1
            print(f"{persona.id}: kept={kept} rejected={rejected}", flush=True)



if __name__ == "__main__":
    main()
