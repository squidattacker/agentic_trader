"""CLI entry point for the agentic trader."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from .agent import TradeAgent
from .config import load_settings
from .memory import MemoryStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the agentic trade advisor")
    parser.add_argument("--config", type=str, default=None, help="Path to settings YAML")
    parser.add_argument("--symbol", type=str, default=None, help="Symbol to analyze")
    parser.add_argument("--date", type=str, default=None, help="ISO date (defaults to today)")
    parser.add_argument("--news-polarity", type=str, default=None, choices=["up", "down", "neutral"], help="Override news polarity")
    parser.add_argument("--news-strength", type=float, default=None, help="Override news strength 0-1")
    parser.add_argument("--news-risk", type=str, default=None, choices=["risk_on", "risk_off", "neutral"], help="Override risk sentiment")
    parser.add_argument("--news-notes", type=str, default=None, help="News summary notes")
    parser.add_argument(
        "--loop",
        dest="loop",
        action="store_true",
        default=True,
        help="Run continuously, sleeping between iterations (default)",
    )
    parser.add_argument(
        "--run-once",
        dest="loop",
        action="store_false",
        help="Run a single iteration and exit",
    )
    parser.add_argument("--interval-seconds", type=int, default=60, help="Sleep duration between loop iterations")
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Number of iterations to run when --loop is set (default infinite)",
    )
    parser.add_argument(
        "--keep-looping",
        action="store_true",
        help="Continue looping even after a trade signal is detected",
    )
    return parser.parse_args()


def build_news_overrides(args: argparse.Namespace) -> Dict[str, str]:
    overrides: Dict[str, str] = {}
    if args.news_polarity:
        overrides["polarity"] = args.news_polarity
    if args.news_strength is not None:
        overrides["strength"] = str(args.news_strength)
    if args.news_risk:
        overrides["risk_sentiment"] = args.news_risk
    if args.news_notes:
        overrides["notes"] = args.news_notes
    return overrides


def main() -> None:
    args = parse_args()
    config_path = Path(args.config) if args.config else None
    settings = load_settings(config_path)
    if args.symbol:
        settings = replace(settings, symbol=args.symbol)
    symbol = settings.symbol
    fixed_date = datetime.fromisoformat(args.date).date() if args.date else None
    memory = MemoryStore()
    agent = TradeAgent(settings, memory)
    overrides = build_news_overrides(args)
    overrides_payload = overrides or None
    if args.loop:
        run_loop(
            agent,
            symbol,
            fixed_date,
            overrides_payload,
            interval_seconds=max(1, args.interval_seconds),
            max_iterations=args.max_iterations,
            stop_on_heat=not args.keep_looping,
        )
        return
    analysis_date = fixed_date or datetime.now(timezone.utc).date()
    output = agent.run(symbol, analysis_date, overrides_payload)
    print_iteration_output(analysis_date, output)


def run_loop(
    agent: TradeAgent,
    symbol: str,
    fixed_date,
    overrides: Optional[Dict[str, str]],
    interval_seconds: int,
    max_iterations: Optional[int],
    stop_on_heat: bool,
) -> None:
    iteration = 0
    try:
        while True:
            if max_iterations is not None and iteration >= max_iterations:
                break
            iteration += 1
            analysis_date = fixed_date or datetime.now(timezone.utc).date()
            print(f"\n[Iteration {iteration} | {analysis_date}]", flush=True)
            output = agent.run(symbol, analysis_date, overrides)
            print_iteration_output(analysis_date, output)
            if stop_on_heat and output.has_heat:
                break
            if max_iterations is not None and iteration >= max_iterations:
                break
            time.sleep(interval_seconds)
    except KeyboardInterrupt:
        print("\nLoop interrupted by user.")


def print_iteration_output(analysis_date, output) -> None:
    print(output.temperature_summary)
    print(f"Heat detected: {output.has_heat} (score={output.heat_score})")
    if output.plan:
        print("Suggested plan:")
        print(json.dumps(output.plan, indent=2, ensure_ascii=False))
    if output.has_heat:
        alert = "Trade timing reached — action recommended."
        print(f"\033[91m{alert}\033[0m")


if __name__ == "__main__":
    main()
