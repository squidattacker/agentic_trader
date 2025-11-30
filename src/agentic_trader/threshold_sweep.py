"""Grid-search delta/heat thresholds to maximize meaningful phase transitions."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import date
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Tuple

from .config import load_settings
from .memory import MemoryStore
from .phase_transition import collect_latent_states, detect_phase_transitions, load_price_history
from .agent import TradeAgent


def frange(start: float, stop: float, step: float) -> Iterable[float]:
    value = start
    while value <= stop + 1e-9:
        yield round(value, 6)
        value += step


def evaluate_combo(metrics: List[Dict[str, object]], delta_thr: float, heat_floor: float) -> Dict[str, float]:
    transitions = detect_phase_transitions(metrics, delta_thr, heat_floor, top_n=len(metrics))
    count = len(transitions)
    if not transitions:
        return {
            "count": 0,
            "avg_phase_score": 0.0,
            "avg_abs_move": 0.0,
            "avg_next_move": 0.0,
            "avg_heat": 0.0,
            "avg_delta": 0.0,
            "positive_rate": 0.0,
            "score": 0.0,
        }
    abs_moves = [abs(t["next_change"]) for t in transitions]
    next_moves = [t["next_change"] for t in transitions]
    phase_scores = [t["phase_score"] for t in transitions]
    heats = [t["heat"] for t in transitions]
    deltas = [t["delta_heat"] for t in transitions]
    positives = [1 for t in transitions if t["next_change"] >= 0]
    score = sum(abs_moves)
    return {
        "count": count,
        "avg_phase_score": mean(phase_scores),
        "avg_abs_move": mean(abs_moves),
        "avg_next_move": mean(next_moves),
        "avg_heat": mean(heats),
        "avg_delta": mean(deltas),
        "positive_rate": sum(positives) / count,
        "score": score,
    }


def build_report(metrics: List[Dict[str, object]], grid: List[Tuple[float, float]]) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for delta_thr, heat_floor in grid:
        stats = evaluate_combo(metrics, delta_thr, heat_floor)
        stats.update({"delta_thr": delta_thr, "heat_floor": heat_floor})
        rows.append(stats)
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows


def format_percent(value: float) -> str:
    return f"{value * 100:5.2f}%"


def print_table(rows: List[Dict[str, float]], limit: int) -> None:
    if not rows:
        print("No rows to display.")
        return
    header = (
        f"{'#':>2}  {'Δthr':>6}  {'HeatMin':>8}  {'Count':>5}  {'Score':>7}  {'|NextΔ|':>8}  "
        f"{'NextΔ':>8}  {'Phase':>7}  {'Heat':>6}  {'Pos%':>6}"
    )
    print(header)
    print("-" * len(header))
    for idx, row in enumerate(rows[:limit], start=1):
        print(
            f"{idx:>2}  {row['delta_thr']:>6.3f}  {row['heat_floor']:>8.3f}  {row['count']:>5}  "
            f"{row['score']:>7.3f}  {row['avg_abs_move']:>8.4f}  {row['avg_next_move']:>8.4f}  "
            f"{row['avg_phase_score']:>7.4f}  {row['avg_heat']:>6.3f}  {format_percent(row['positive_rate']):>6}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid-search delta/heat thresholds for phase detection")
    parser.add_argument("--config", type=str, default=None, help="Settings YAML path")
    parser.add_argument("--symbol", type=str, default=None, help="Symbol to analyze")
    parser.add_argument("--start-date", type=str, default=None, help="Inclusive start date")
    parser.add_argument("--end-date", type=str, default=None, help="Inclusive end date")
    parser.add_argument("--delta-min", type=float, default=0.05)
    parser.add_argument("--delta-max", type=float, default=0.4)
    parser.add_argument("--delta-step", type=float, default=0.05)
    parser.add_argument("--heat-min", type=float, default=0.3)
    parser.add_argument("--heat-max", type=float, default=0.9)
    parser.add_argument("--heat-step", type=float, default=0.1)
    parser.add_argument("--top", type=int, default=10, help="Rows to display")
    args = parser.parse_args()

    settings = load_settings(Path(args.config) if args.config else None)
    if args.symbol:
        settings = replace(settings, symbol=args.symbol)
    symbol = settings.symbol

    memory = MemoryStore()
    agent = TradeAgent(settings, memory)

    rows = load_price_history(symbol)
    start_date = date.fromisoformat(args.start_date) if args.start_date else rows[0]["date"]
    end_date = date.fromisoformat(args.end_date) if args.end_date else rows[-1]["date"]

    metrics = collect_latent_states(agent, rows, start_date, end_date)
    grid = [
        (delta_thr, heat_floor)
        for delta_thr in frange(args.delta_min, args.delta_max, args.delta_step)
        for heat_floor in frange(args.heat_min, args.heat_max, args.heat_step)
    ]
    rows = build_report(metrics, grid)
    print_table(rows, args.top)


if __name__ == "__main__":
    main()
