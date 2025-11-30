"""Utilities for reading prior trade plans, results, and feedback."""
from __future__ import annotations

from statistics import mean
from typing import Dict, List

from .memory import MemoryStore


def build_trade_context(symbol: str, memory: MemoryStore, max_recent: int) -> Dict[str, object]:
    plans = sorted(
        memory.filter_by_symbol("trade_plans", symbol),
        key=lambda r: r.get("date", ""),
    )[-max_recent:]
    results = [r for r in memory.filter_by_symbol("trade_results", symbol)]
    feedback = [r for r in memory.filter_by_symbol("user_feedback", symbol)]
    win_rate = _compute_win_rate(results)
    avg_feedback = _compute_avg_feedback(feedback)
    return {
        "recent_plans": plans,
        "recent_results": results,
        "user_feedback": feedback,
        "win_rate": win_rate,
        "avg_feedback": avg_feedback,
    }


def _compute_win_rate(results: List[Dict[str, object]]) -> float:
    tagged = [r for r in results if r.get("outcome") in {"win", "lose"}]
    if not tagged:
        return 0.0
    wins = sum(1 for r in tagged if r.get("outcome") == "win")
    return wins / len(tagged)


def _compute_avg_feedback(feedback: List[Dict[str, object]]) -> float:
    ratings = [float(r.get("rating", 0.0)) for r in feedback if r.get("rating") is not None]
    return mean(ratings) if ratings else 0.0
