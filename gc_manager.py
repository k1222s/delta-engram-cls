"""Stage 4-B: Utility-Based Garbage Collection (GC) vs Naive LRU / LFU.

Implements the DESIGN_VISION.md forgetting principle:
  - Prohibits naive frequency/recency (LRU/LFU) eviction which discards rare-critical slots
    while retaining frequent low-utility noise slots.
  - Ranks slots by:
      gc_score = utility_ema - lambda_kl * kl_penalty_ema
    where utility_ema in [0, 1] and kl_penalty_ema >= 0 (default lambda_kl = 30.0,
    so a 0.033 HardNeg KL penalty cancels 1.0 unit of utility).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple


DEFAULT_LAMBDA_KL = 30.0


@dataclass
class SlotGCRecord:
    key_hash: str
    trigger_str: str
    policy_id: str
    role: str  # "rare_critical" | "frequent_noise" | "normal"
    fire_count: int
    last_fired_at: str  # ISO-8601 UTC string (lexicographically sortable)
    utility_ema: float
    kl_penalty_ema: float
    gc_score: float


def compute_gc_score(utility_ema: float, kl_penalty_ema: float, lambda_kl: float = DEFAULT_LAMBDA_KL) -> float:
    return float(utility_ema) - float(lambda_kl) * float(kl_penalty_ema)


def select_evictions(
    records: Sequence[SlotGCRecord],
    capacity_k: int,
    policy: str,  # "utility" | "lru" | "lfu"
) -> Tuple[List[SlotGCRecord], List[SlotGCRecord]]:
    """Return (kept_records, evicted_records) for capacity limit K under the given GC policy."""
    assert policy in ("utility", "lru", "lfu"), f"Unknown GC policy: {policy}"
    if len(records) <= capacity_k:
        return list(records), []

    if policy == "utility":
        # Keep highest gc_score; tie-break by lower kl_penalty_ema
        ranked = sorted(records, key=lambda r: (r.gc_score, -r.kl_penalty_ema), reverse=True)
    elif policy == "lru":
        # Keep most recently fired (ISO-8601 timestamp descending)
        ranked = sorted(records, key=lambda r: (r.last_fired_at, r.fire_count), reverse=True)
    else:  # "lfu"
        # Keep highest fire_count; tie-break by most recent
        ranked = sorted(records, key=lambda r: (r.fire_count, r.last_fired_at), reverse=True)

    kept = ranked[:capacity_k]
    evicted = ranked[capacity_k:]
    return kept, evicted


def compare_gc_policies(
    records: Sequence[SlotGCRecord],
    capacity_k: int = 4,
    lambda_kl: float = DEFAULT_LAMBDA_KL,
) -> Dict[str, Any]:
    """Run Utility, Naive LRU, and Naive LFU GC side-by-side and return structured comparison."""
    out: Dict[str, Any] = {
        "capacity_k": capacity_k,
        "lambda_kl": lambda_kl,
        "total_slots_before": len(records),
        "policies": {},
    }
    for pol in ("utility", "lru", "lfu"):
        kept, evicted = select_evictions(records, capacity_k=capacity_k, policy=pol)
        rare_survived = all(
            any(k.key_hash == r.key_hash for k in kept)
            for r in records
            if r.role == "rare_critical"
        )
        noise_kept = sum(1 for k in kept if k.role == "frequent_noise")
        out["policies"][pol] = {
            "kept_triggers": [k.trigger_str for k in kept],
            "kept_hashes": [k.key_hash for k in kept],
            "evicted_triggers": [e.trigger_str for e in evicted],
            "evicted_hashes": [e.key_hash for e in evicted],
            "rare_critical_survived": rare_survived,
            "frequent_noise_retained_count": noise_kept,
            "kept_mean_utility": sum(k.utility_ema for k in kept) / max(len(kept), 1),
            "kept_mean_kl": sum(k.kl_penalty_ema for k in kept) / max(len(kept), 1),
        }
    return out
