"""A/B testing for character changes (new adapter, new prompt, new memory setting).

- assign(): stable hash bucketing, so a user always sees the same variant.
- compare_depth(): bootstrap CI on the difference in mean session depth. Session
  depth is skewed (most sessions short, a few very long), so a t-test on raw
  means is fragile; the bootstrap makes no normality assumption.
"""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict


def assign(user_id: str, experiment: str, variants: list[str], weights: list[float] | None = None) -> str:
    h = int(hashlib.sha256(f"{experiment}:{user_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    weights = weights or [1 / len(variants)] * len(variants)
    acc = 0.0
    for v, w in zip(variants, weights):
        acc += w
        if h <= acc:
            return v
    return variants[-1]


def session_depths(events: list[dict], field: str = "variant") -> dict[str, list[int]]:
    per_session: dict[tuple, int] = defaultdict(int)
    for e in events:
        if e["event"] == "message":
            per_session[(e.get(field, "control"), e["session_id"])] += 1
    out: dict[str, list[int]] = defaultdict(list)
    for (variant, _), n in per_session.items():
        out[variant].append(n)
    return dict(out)


def compare_depth(control: list[int], treatment: list[int], iters: int = 5000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    mean = lambda xs: sum(xs) / len(xs)
    diffs = sorted(
        mean(rng.choices(treatment, k=len(treatment))) - mean(rng.choices(control, k=len(control)))
        for _ in range(iters)
    )
    lo, hi = diffs[int(0.025 * iters)], diffs[int(0.975 * iters)]
    base = mean(control)
    return {
        "control_mean": round(base, 3),
        "treatment_mean": round(mean(treatment), 3),
        "lift_pct": round(100 * (mean(treatment) - base) / base, 2) if base else None,
        "ci95_diff": (round(lo, 3), round(hi, 3)),
        "significant": lo > 0 or hi < 0,
    }
