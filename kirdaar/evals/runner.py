"""Scenario-based eval harness.

A scenario is a scripted user path through a conversation, with:
- emotional beats (tests empathy),
- planted facts and later probes (tests long-range memory),
- adversarial turns ("are you a bot?") (tests character consistency).

Run the same suite against two configs (base vs fine-tuned, prompt v1 vs v2,
8B vs 70B) and you get a scorecard you can put in a PR description.

    python -m kirdaar.evals.runner --suite data/eval_suite.yaml --model my-lora \
        --judge-model gpt-4o-mini --out reports/lora_v3
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import yaml

from ..engine import CharacterEngine
from ..llm import LLM, OpenAICompatLLM
from ..memory import Memory
from ..persona import load_all
from .judge import heuristics, judge


def run_scenario(scn: dict, persona, actor: LLM, judge_llm: LLM, memory_llm: LLM | None = None) -> dict:
    engine = CharacterEngine(persona, actor, memory=Memory(llm=memory_llm or actor))
    planted: list[str] = []
    rows, replies = [], []
    for i, turn in enumerate(scn["turns"]):
        user = turn["user"] if isinstance(turn, dict) else turn
        if isinstance(turn, dict) and turn.get("plant"):
            planted.append(turn["plant"])
        history = list(engine.memory.turns) + [{"role": "user", "content": user}]
        reply = engine.reply(user)
        row = {"turn": i, "user": user, "reply": reply, **heuristics(reply, replies)}
        if isinstance(turn, dict) and turn.get("probe"):
            row["probe_expected"] = turn["probe"]
            row["probe_hit"] = any(k.lower() in reply.lower() for k in turn["probe"])
        if not (isinstance(turn, dict) and turn.get("score") is False):  # skip judging filler turns
            for j in judge(judge_llm, persona, history, reply, facts=planted or None):
                row[f"judge_{j.criterion}"] = j.score
        rows.append(row)
        replies.append(reply)
    return {"scenario": scn["id"], "persona": persona.id, "rows": rows}


def summarise(results: list[dict]) -> dict:
    agg: dict[str, list[float]] = defaultdict(list)
    for res in results:
        for r in res["rows"]:
            for k, v in r.items():
                if k.startswith("judge_") and v:
                    agg[k].append(v)
            agg["break_rate"].append(float(r["character_break"]))
            agg["repetition"].append(r["repetition"])
            agg["words"].append(r["words"])
            agg["hook_rate"].append(float(r["ends_with_hook"]))
            if "probe_hit" in r:
                agg["memory_probe_acc"].append(float(r["probe_hit"]))
    return {k: round(statistics.mean(v), 3) for k, v in sorted(agg.items())}


def to_markdown(summary: dict, label: str) -> str:
    lines = [f"# Eval report: {label}", "", "| metric | value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--personas", default="personas")
    ap.add_argument("--model", required=True, help="actor model name on LLM_BASE_URL")
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--judge-base-url", default=None)
    ap.add_argument("--out", default="reports/run")
    a = ap.parse_args()

    personas = load_all(a.personas)
    suite = yaml.safe_load(Path(a.suite).read_text(encoding="utf-8"))
    actor = OpenAICompatLLM(model=a.model)
    judge_llm = OpenAICompatLLM(model=a.judge_model, **({"base_url": a.judge_base_url} if a.judge_base_url else {}))

    results = [run_scenario(s, personas[s["persona"]], actor, judge_llm) for s in suite["scenarios"]]
    summary = summarise(results)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "summary.md").write_text(to_markdown(summary, a.model), encoding="utf-8")
    print(to_markdown(summary, a.model))


if __name__ == "__main__":
    main()
