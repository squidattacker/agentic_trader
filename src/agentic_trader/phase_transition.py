"""Detect and log moments when market heat surges (phase transitions)."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional

from .agent import TradeAgent
from .config import PROJECT_ROOT, load_settings
from .memory import MemoryStore
from .trade_history import build_trade_context


def parse_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    return datetime.fromisoformat(value).date()


def load_price_history(symbol: str) -> List[Dict[str, object]]:
    path = PROJECT_ROOT / "data" / "market_data" / f"{symbol}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Historical CSV not found for {symbol}: {path}")
    with path.open() as handle:
        reader = csv.DictReader(handle)
        rows = []
        for raw in reader:
            if not raw.get("date"):
                continue
            try:
                rows.append(
                    {
                        "date": datetime.fromisoformat(raw["date"]).date(),
                        "close": float(raw["close"]),
                    }
                )
            except (ValueError, KeyError):
                continue
    rows.sort(key=lambda r: r["date"])
    if len(rows) < 2:
        raise ValueError("Need at least two days of history")
    return rows


def collect_latent_states(
    agent: TradeAgent,
    rows: List[Dict[str, object]],
    start_date: Optional[date],
    end_date: Optional[date],
) -> List[Dict[str, object]]:
    metrics: List[Dict[str, object]] = []
    for idx in range(len(rows) - 1):
        current = rows[idx]
        next_row = rows[idx + 1]
        current_date: date = current["date"]
        if start_date and current_date < start_date:
            continue
        if end_date and current_date > end_date:
            break
        snapshot = agent.market.get_market_snapshot(agent.settings.symbol, current_date, agent.settings.lookback_days)
        history = snapshot.get("lookback", [])
        similar_days = agent.matcher.find_similar_days(snapshot, history, agent.settings.similar_days)
        sentiment = agent.news.get_sentiment(agent.settings.symbol, current_date)
        social_sentiment = agent.social.get_sentiment(agent.settings.symbol, current_date)
        trade_context = build_trade_context(agent.settings.symbol, agent.memory, agent.settings.max_recent_plans)
        breakdown = agent._compute_heat_components(snapshot, similar_days, sentiment, social_sentiment, trade_context)  # noqa: SLF001
        components = {
            key: value
            for key, value in breakdown.items()
            if key not in {"heat", "raw_heat"}
        }
        next_change = (next_row["close"] - current["close"]) / current["close"]
        metrics.append(
            {
                "date": current_date,
                "heat": breakdown["heat"],
                "raw_heat": breakdown["raw_heat"],
                "components": components,
                "similar_days": similar_days,
                "snapshot": snapshot,
                "sentiment": sentiment,
                "social": social_sentiment,
                "trade_context": trade_context,
                "next_change": next_change,
            }
        )
    return metrics


def detect_phase_transitions(
    metrics: List[Dict[str, object]],
    delta_threshold: float,
    heat_floor: float,
    top_n: int,
) -> List[Dict[str, object]]:
    transitions: List[Dict[str, object]] = []
    prev_heat = None
    for row in metrics:
        delta = None
        if prev_heat is not None:
            delta = row["heat"] - prev_heat
        prev_heat = row["heat"]
        if delta is None or delta <= 0:
            continue
        if delta < delta_threshold and row["heat"] < heat_floor:
            continue
        components = row["components"]
        sorted_latents = sorted(components.items(), key=lambda kv: abs(kv[1]), reverse=True)
        dominant = sorted_latents[0] if sorted_latents else ("momentum", 0.0)
        row_copy = dict(row)
        row_copy["delta_heat"] = delta
        row_copy["dominant_latent"] = {
            "name": dominant[0],
            "value": dominant[1],
        }
        row_copy["phase_score"] = row["heat"] * delta
        row_copy["latent_rank"] = sorted_latents
        transitions.append(row_copy)
    transitions.sort(key=lambda r: (r["phase_score"], r["delta_heat"]), reverse=True)
    return transitions[:top_n]


def persist_transitions(memory: MemoryStore, symbol: str, transitions: List[Dict[str, object]]) -> None:
    if not transitions:
        return
    existing = memory.load("phase_transitions")
    kept = [
        record
        for record in existing
        if not any(record.get("symbol") == symbol and record.get("date") == t["date"].isoformat() for t in transitions)
    ]
    for item in transitions:
        kept.append(
            {
                "symbol": symbol,
                "date": item["date"].isoformat(),
                "heat": round(item["heat"], 4),
                "delta_heat": round(item["delta_heat"], 4),
                "next_change": round(item["next_change"], 5),
                "dominant_latent": item["dominant_latent"],
                "components": {key: round(value, 4) for key, value in item["components"].items()},
            }
        )
    memory.save("phase_transitions", kept)


def print_transitions(transitions: List[Dict[str, object]]) -> None:
    if not transitions:
        print("No phase transitions met the criteria.")
        return
    print("Phase transitions (ranked by phase score)")
    print("========================================")
    for entry in transitions:
        date_str = entry["date"].isoformat()
        next_pct = entry["next_change"] * 100
        delta_pct = entry["delta_heat"] * 100
        dominant = entry["dominant_latent"]
        print(
            f"{date_str} | heat {entry['heat']:.3f} (+{entry['delta_heat']:.3f}) | nextΔ {next_pct:.2f}% | "
            f"phase_score={entry['phase_score']:.4f}"
        )
        print(f"  dominant latent: {dominant['name']} ({dominant['value']:+.3f})")
        ranked_preview = ", ".join(
            f"{name}({value:+.3f})" for name, value in entry["latent_rank"][:4]
        )
        print(f"  latent mix: {ranked_preview}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan historical data for heat phase transitions")
    parser.add_argument("--config", type=str, default=None, help="Optional settings YAML path")
    parser.add_argument("--symbol", type=str, default=None, help="Symbol to analyze")
    parser.add_argument("--start-date", type=str, default=None, help="Inclusive start date")
    parser.add_argument("--end-date", type=str, default=None, help="Inclusive end date")
    parser.add_argument("--delta-threshold", type=float, default=0.08, help="Minimum heat delta to treat as transition")
    parser.add_argument("--heat-floor", type=float, default=0.4, help="Absolute heat floor to flag transitions even if delta is small")
    parser.add_argument("--top-n", type=int, default=3, help="How many transitions to display")
    parser.add_argument("--no-persist", action="store_true", help="Skip writing transitions to memory")
    args = parser.parse_args()

    settings = load_settings(Path(args.config) if args.config else None)
    if args.symbol:
        settings = replace(settings, symbol=args.symbol)

    memory = MemoryStore()
    agent = TradeAgent(settings, memory)

    rows = load_price_history(settings.symbol)
    start_date = parse_date(args.start_date) or rows[0]["date"]
    end_date = parse_date(args.end_date) or rows[-2]["date"]

    metrics = collect_latent_states(agent, rows, start_date, end_date)
    transitions = detect_phase_transitions(metrics, args.delta_threshold, args.heat_floor, args.top_n)
    print_transitions(transitions)

    if not args.no_persist:
        persist_transitions(memory, settings.symbol, transitions)
        print(f"Stored {len(transitions)} transition(s) to memory/phase_transitions.json for continual learning.")


if __name__ == "__main__":
    main()
