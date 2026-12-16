"""Engagement metrics computed from the JSONL event log the engine writes.

These are the numbers a consumer AI-entertainment company lives on:
- depth:       messages per session (median + p75). The north star for chat.
- session_min: minutes per session.
- d1 / d7:     share of users who come back 1 / 7 days after their first day.
- user_effort: average user message length. Longer = more invested.
- break_rate:  share of replies flagged as breaking character.
- ttft_p50/p95: time to first token, in seconds (users feel this).
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

DAY = 86400


def load_events(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, round(q * (len(s) - 1))))
    return s[idx]


def compute(events: list[dict], by: str | None = None) -> dict:
    """by='persona' (or any event field, e.g. 'variant' for A/B tests) splits the report."""
    if by:
        groups = defaultdict(list)
        for e in events:
            groups[e.get(by, "unknown")].append(e)
        return {k: compute(v) for k, v in sorted(groups.items())}

    msgs = [e for e in events if e["event"] == "message"]
    sessions: dict[str, list[dict]] = defaultdict(list)
    user_days: dict[str, set[int]] = defaultdict(set)
    for e in msgs:
        sessions[e["session_id"]].append(e)
        user_days[e["user_id"]].add(int(e["ts"] // DAY))

    depths = [len(v) for v in sessions.values()]
    durations = [(max(x["ts"] for x in v) - min(x["ts"] for x in v)) / 60 for v in sessions.values()]

    def retained(offset: int) -> float:
        eligible = [d for d in user_days.values() if d]
        if not eligible:
            return 0.0
        return sum(1 for d in eligible if (min(d) + offset) in d) / len(eligible)

    ttfts = [e["ttft_s"] for e in msgs if e.get("ttft_s") is not None]
    return {
        "users": len(user_days),
        "sessions": len(sessions),
        "messages": len(msgs),
        "depth_median": statistics.median(depths) if depths else 0,
        "depth_p75": pct(depths, 0.75),
        "session_min_median": round(statistics.median(durations), 2) if durations else 0,
        "d1_retention": round(retained(1), 3),
        "d7_retention": round(retained(7), 3),
        "user_effort_chars": round(statistics.mean(e["user_chars"] for e in msgs), 1) if msgs else 0,
        "break_rate": round(sum("character_break" in e.get("flags", []) for e in msgs) / max(len(msgs), 1), 4),
        "ttft_p50": round(pct(ttfts, 0.5), 3),
        "ttft_p95": round(pct(ttfts, 0.95), 3),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Engagement report from an event log")
    ap.add_argument("log")
    ap.add_argument("--by", default=None, help="split by field, e.g. persona or variant")
    a = ap.parse_args()
    print(json.dumps(compute(load_events(a.log), by=a.by), indent=2))
