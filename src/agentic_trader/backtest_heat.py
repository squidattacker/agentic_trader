"""Ad-hoc backtest to verify when the agent detects market heat on historical data."""
from __future__ import annotations

import argparse
import csv
import tempfile
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional

from .agent import TradeAgent
from .config import PROJECT_ROOT, load_settings
from .memory import MemoryStore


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
                close = float(raw["close"])
                next_row = {
                    "date": datetime.fromisoformat(raw["date"]).date(),
                    "close": close,
                }
            except (ValueError, KeyError):
                continue
            rows.append(next_row)
    rows.sort(key=lambda r: r["date"])
    if len(rows) < 2:
        raise ValueError("Need at least two days of history to evaluate next-day outcomes")
    return rows


def run_backtest(
    agent: TradeAgent,
    rows: List[Dict[str, object]],
    start_date: Optional[date],
    end_date: Optional[date],
) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    for idx in range(len(rows) - 1):
        current = rows[idx]
        next_row = rows[idx + 1]
        current_date: date = current["date"]
        if start_date and current_date < start_date:
            continue
        if end_date and current_date > end_date:
            break
        output = agent.run(agent.settings.symbol, current_date)
        next_change = (next_row["close"] - current["close"]) / current["close"]
        direction = (output.plan or {}).get("direction") if output.plan else None
        directional_return = None
        hit = None
        if output.has_heat and direction:
            directional_return = next_change if direction == "long" else -next_change
            hit = directional_return > 0
        results.append(
            {
                "date": current_date,
                "close": current["close"],
                "next_close": next_row["close"],
                "heat": output.heat_score,
                "has_heat": output.has_heat,
                "direction": direction,
                "next_change": next_change,
                "directional_return": directional_return,
                "hit": hit,
            }
        )
    return results


def summarize(results: List[Dict[str, object]]) -> Dict[str, object]:
    signals = [r for r in results if r["has_heat"] and r["direction"]]
    hits = [r for r in signals if r["hit"]]
    avg_signal_move = mean(r["directional_return"] for r in signals) if signals else 0.0
    avg_abs_move = mean(abs(r["next_change"]) for r in signals) if signals else 0.0
    avg_heat = mean(r["heat"] for r in signals) if signals else 0.0
    heat_series = [r["heat"] for r in results]
    next_moves = [r["next_change"] for r in results]
    abs_moves = [abs(v) for v in next_moves]
    return {
        "total_days": len(results),
        "signals": len(signals),
        "hit_rate": len(hits) / len(signals) if signals else 0.0,
        "avg_directional_return": avg_signal_move,
        "avg_abs_move": avg_abs_move,
        "avg_heat": avg_heat,
        "corr_heat_abs_move": pearson(heat_series, abs_moves),
        "corr_heat_signed_move": pearson(heat_series, next_moves),
    }


def pearson(series_a: List[float], series_b: List[float]) -> float:
    if len(series_a) != len(series_b) or len(series_a) < 2:
        return 0.0
    mean_a = mean(series_a)
    mean_b = mean(series_b)
    num = 0.0
    var_a = 0.0
    var_b = 0.0
    for a_val, b_val in zip(series_a, series_b):
        da = a_val - mean_a
        db = b_val - mean_b
        num += da * db
        var_a += da * da
        var_b += db * db
    denom = (var_a * var_b) ** 0.5
    return num / denom if denom else 0.0


def format_percent(value: Optional[float]) -> str:
    if value is None:
        return "-"
    return f"{value * 100:5.2f}%"


def print_table(results: List[Dict[str, object]]) -> None:
    header = f"{'Date':<12}{'Close':>10}{'Heat':>8}{'Signal':>8}{'Dir':>6}{'Next Close':>12}{'NextΔ%':>10}{'Hit':>6}{'DirΔ%':>10}"
    print(header)
    print("-" * len(header))
    for row in results:
        date_str = row["date"].isoformat()
        close = f"{row['close']:,.2f}"
        heat = f"{row['heat']:>6.3f}"
        signal = "yes" if row["has_heat"] else "no"
        direction = row["direction"] or "-"
        next_close = f"{row['next_close']:,.2f}"
        hit = "yes" if row["hit"] else ("no" if row["hit"] is False else "-")
        dir_return = format_percent(row["directional_return"])
        line = f"{date_str:<12}{close:>10}{heat:>8}{signal:>8}{direction:>6}{next_close:>12}{format_percent(row['next_change']):>10}{hit:>6}{dir_return:>10}"
        print(line)


def print_summary(summary: Dict[str, object]) -> None:
    print("\nSummary")
    print("=======")
    print(f"Evaluated days: {summary['total_days']}")
    print(f"Signals: {summary['signals']} ({summary['signals'] / summary['total_days'] * 100:.1f}% of days)")
    if summary["signals"]:
        print(f"Hit rate: {summary['hit_rate'] * 100:.1f}%")
        print(f"Avg directional return (next day): {summary['avg_directional_return'] * 100:.2f}%")
        print(f"Avg absolute next-day move when signaled: {summary['avg_abs_move'] * 100:.2f}%")
        print(f"Avg heat among signals: {summary['avg_heat']:.3f}")
    else:
        print("No signals met the heat threshold in the selected window.")
    print(f"Correlation(heat, |nextΔ|): {summary['corr_heat_abs_move']:.2f}")
    print(f"Correlation(heat, signed nextΔ): {summary['corr_heat_signed_move']:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest heat detection against historical closes")
    parser.add_argument("--config", type=str, default=None, help="Optional settings YAML path")
    parser.add_argument("--symbol", type=str, default=None, help="Symbol to test")
    parser.add_argument("--start-date", type=str, default=None, help="Inclusive start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="Inclusive end date (YYYY-MM-DD)")
    args = parser.parse_args()

    settings = load_settings(Path(args.config) if args.config else None)
    if args.symbol:
        settings = replace(settings, symbol=args.symbol)

    rows = load_price_history(settings.symbol)
    start_date = parse_date(args.start_date) or rows[0]["date"]
    end_date = parse_date(args.end_date) or rows[-2]["date"]

    with tempfile.TemporaryDirectory() as tmpdir:
        memory = MemoryStore(base_dir=Path(tmpdir))
        agent = TradeAgent(settings, memory)
        results = run_backtest(agent, rows, start_date, end_date)

    print_table(results)
    summary = summarize(results)
    print_summary(summary)


if __name__ == "__main__":
    main()
