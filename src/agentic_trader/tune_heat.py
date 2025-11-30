"""Autotune heat component weights using stored phase transitions."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import date, datetime
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional

from .agent import TradeAgent
from .config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Settings, load_settings
from .memory import MemoryStore
from .trade_history import build_trade_context


MIN_MAGNITUDE_WEIGHT = 0.05


def parse_date(value: str) -> date:
    return datetime.fromisoformat(value).date()


def load_price_lookup(symbol: str) -> Dict[date, float]:
    path = PROJECT_ROOT / "data" / "market_data" / f"{symbol}.csv"
    lookup: Dict[date, float] = {}
    if not path.exists():
        return lookup
    with path.open() as handle:
        header = handle.readline().strip().split(",")
        date_idx = header.index("date") if "date" in header else 0
        close_idx = header.index("close") if "close" in header else len(header) - 1
        for line in handle:
            if not line.strip():
                continue
            parts = line.strip().split(",")
            try:
                record_date = datetime.fromisoformat(parts[date_idx]).date()
                close = float(parts[close_idx])
            except (ValueError, IndexError):
                continue
            lookup[record_date] = close
    return lookup


def compute_next_change(symbol: str, lookup: Dict[date, float], current_date: date) -> Optional[float]:
    if current_date not in lookup:
        return None
    sorted_dates = sorted(lookup)
    try:
        idx = sorted_dates.index(current_date)
    except ValueError:
        return None
    if idx + 1 >= len(sorted_dates):
        return None
    today_close = lookup[sorted_dates[idx]]
    next_close = lookup[sorted_dates[idx + 1]]
    if not today_close:
        return None
    return (next_close - today_close) / today_close


def gather_latent_inputs(
    agent: TradeAgent,
    symbol: str,
    analysis_date: date,
) -> Dict[str, float]:
    snapshot = agent.market.get_market_snapshot(symbol, analysis_date, agent.settings.lookback_days)
    history = snapshot.get("lookback", [])
    similar_days = agent.matcher.find_similar_days(snapshot, history, agent.settings.similar_days)
    sentiment = agent.news.get_sentiment(symbol, analysis_date)
    social_sentiment = agent.social.get_sentiment(symbol, analysis_date)
    trade_context = build_trade_context(symbol, agent.memory, agent.settings.max_recent_plans)

    momentum = abs(float(snapshot.get("momentum", 0.0)))
    volatility = float(snapshot.get("volatility", 0.0))
    sentiment_bias = float(sentiment.get("strength", 0.0))
    if sentiment.get("polarity") == "down":
        sentiment_bias *= -1
    elif sentiment.get("polarity") == "neutral":
        sentiment_bias *= 0.3
    social_score = float(social_sentiment.get("score", 0.0))
    social_volume = float(social_sentiment.get("volume_score", 0.0))
    regime_bias = 0.0
    if similar_days:
        aligned = sum(1 for d in similar_days if d.get("trend") == snapshot.get("trend"))
        regime_bias = aligned / max(1, len(similar_days)) * 0.3

    result_bias = 0.0
    if trade_context.get("recent_results"):
        win_rate = float(trade_context.get("win_rate", 0.0))
        result_bias = win_rate - 0.5
    feedback_bias = 0.0
    if trade_context.get("user_feedback"):
        avg_feedback = float(trade_context.get("avg_feedback", 0.0))
        feedback_bias = (avg_feedback - 3.0) / 10.0

    return {
        "momentum": momentum,
        "volatility": volatility,
        "news": sentiment_bias,
        "social": social_score,
        "social_volume": social_volume,
        "regime": regime_bias,
        "results": result_bias,
        "feedback": feedback_bias,
    }


def load_transition_samples(
    agent: TradeAgent,
    symbol: str,
    transitions: List[Dict[str, object]],
) -> List[Dict[str, object]]:
    if not transitions:
        return []
    closes = load_price_lookup(symbol)
    samples: List[Dict[str, object]] = []
    for entry in transitions:
        try:
            entry_date = parse_date(entry["date"])
        except Exception:
            continue
        features = gather_latent_inputs(agent, symbol, entry_date)
        next_change = entry.get("next_change")
        if next_change is None:
            next_change = compute_next_change(symbol, closes, entry_date)
        if next_change is None:
            continue
        next_change = float(next_change)
        samples.append(
            {
                "date": entry_date,
                "features": features,
                "target": next_change,
                "abs_target": abs(next_change),
            }
        )
    return samples


def weighted_adjustment(current: float, values: List[float], targets: List[float], smoothing: float) -> float:
    if len(values) < 2:
        return current
    if len(values) != len(targets):
        return current
    mean_feat = mean(values)
    mean_target = mean(targets)
    var_feat = mean((val - mean_feat) ** 2 for val in values)
    if var_feat <= 1e-9:
        return current
    covariance = mean((val - mean_feat) * (t - mean_target) for val, t in zip(values, targets))
    best_weight = covariance / var_feat
    tuned = (1 - smoothing) * current + smoothing * best_weight
    return max(-2.0, min(2.0, tuned))


def derive_weights(settings: Settings, samples: List[Dict[str, object]], smoothing: float) -> Dict[str, float]:
    feature_names = [
        "momentum",
        "volatility",
        "news",
        "social",
        "social_volume",
        "regime",
        "results",
        "feedback",
    ]
    signed_targets = [row["target"] for row in samples]
    magnitude_targets = [row["abs_target"] for row in samples]
    values_by_feature: Dict[str, List[float]] = {name: [] for name in feature_names}
    for row in samples:
        for name in feature_names:
            values_by_feature[name].append(row["features"].get(name, 0.0))
    current_weights = {
        "momentum": settings.momentum_weight,
        "volatility": settings.volatility_weight,
        "news": settings.news_weight,
        "social": settings.social_weight,
        "social_volume": settings.social_volume_weight,
        "regime": settings.regime_weight,
        "results": settings.results_weight,
        "feedback": settings.feedback_weight,
    }
    magnitude_features = {"momentum", "volatility", "social_volume", "regime"}
    tuned = {}
    for name in feature_names:
        target_series = magnitude_targets if name in magnitude_features else signed_targets
        tuned_value = weighted_adjustment(current_weights[name], values_by_feature[name], target_series, smoothing)
        if name in magnitude_features:
            tuned_value = max(MIN_MAGNITUDE_WEIGHT, tuned_value)
        tuned[name] = tuned_value
    return tuned


def render_report(new_weights: Dict[str, float], settings: Settings) -> None:
    print("Suggested heat weights")
    print("======================")
    header = f"{'Component':<15}{'Current':>12}{'Tuned':>12}"
    print(header)
    print("-" * len(header))
    ordered = [
        ("momentum", settings.momentum_weight),
        ("volatility", settings.volatility_weight),
        ("news", settings.news_weight),
        ("social", settings.social_weight),
        ("social_volume", settings.social_volume_weight),
        ("regime", settings.regime_weight),
        ("results", settings.results_weight),
        ("feedback", settings.feedback_weight),
    ]
    for name, current in ordered:
        tuned = new_weights.get(name, current)
        print(f"{name:<15}{current:>12.3f}{tuned:>12.3f}")


def write_settings_file(settings: Settings, path: Path) -> None:
    data = asdict(settings)
    try:
        import yaml  # type: ignore

        with path.open("w") as handle:
            yaml.safe_dump(data, handle, sort_keys=False)
    except Exception:
        lines = [
            f"symbol: {settings.symbol}",
            f"lookback_days: {settings.lookback_days}",
            f"similar_days: {settings.similar_days}",
            f"heat_threshold: {settings.heat_threshold}",
            f"max_recent_plans: {settings.max_recent_plans}",
            f"momentum_weight: {settings.momentum_weight}",
            f"volatility_weight: {settings.volatility_weight}",
            f"regime_weight: {settings.regime_weight}",
            f"results_weight: {settings.results_weight}",
            f"feedback_weight: {settings.feedback_weight}",
            f"news_weight: {settings.news_weight}",
            f"social_weight: {settings.social_weight}",
            f"social_volume_weight: {settings.social_volume_weight}",
            "data_sources:",
        ]
        for source in settings.data_sources:
            lines.append(f"  - {source}")
        path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune heat weights from stored phase transitions")
    parser.add_argument("--config", type=str, default=None, help="Settings YAML (defaults to config/settings.yaml)")
    parser.add_argument("--symbol", type=str, default=None, help="Symbol to tune")
    parser.add_argument("--smoothing", type=float, default=0.6, help="Blend factor between old/new weights (0-1)")
    parser.add_argument("--apply", action="store_true", help="Write tuned weights back to the config file")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Alternate path for the tuned config (defaults to config/settings.tuned.yaml when not applying)",
    )
    args = parser.parse_args()

    config_path = Path(args.config) if args.config else DEFAULT_CONFIG_PATH
    settings = load_settings(config_path)
    if args.symbol:
        settings = replace(settings, symbol=args.symbol)
    symbol = settings.symbol

    smoothing = min(1.0, max(0.0, args.smoothing))

    memory = MemoryStore()
    transitions = [entry for entry in memory.load("phase_transitions") if entry.get("symbol") == symbol]
    if not transitions:
        raise SystemExit(f"No stored phase transitions for {symbol}. Run phase_transition scanner first.")

    agent = TradeAgent(settings, memory)
    samples = load_transition_samples(agent, symbol, transitions)
    if len(samples) < 2:
        raise SystemExit("Need at least two samples with outcomes to tune weights.")

    tuned_weights = derive_weights(settings, samples, smoothing)
    render_report(tuned_weights, settings)

    if args.apply:
        updated = replace(
            settings,
            momentum_weight=tuned_weights["momentum"],
            volatility_weight=tuned_weights["volatility"],
            news_weight=tuned_weights["news"],
            social_weight=tuned_weights["social"],
            social_volume_weight=tuned_weights["social_volume"],
            regime_weight=tuned_weights["regime"],
            results_weight=tuned_weights["results"],
            feedback_weight=tuned_weights["feedback"],
        )
        write_settings_file(updated, config_path)
        print(f"Updated weights written to {config_path}")
        return

    output_path = Path(args.output) if args.output else (PROJECT_ROOT / "config" / "settings.tuned.yaml")
    updated = replace(
        settings,
        momentum_weight=tuned_weights["momentum"],
        volatility_weight=tuned_weights["volatility"],
        news_weight=tuned_weights["news"],
        social_weight=tuned_weights["social"],
        social_volume_weight=tuned_weights["social_volume"],
        regime_weight=tuned_weights["regime"],
        results_weight=tuned_weights["results"],
        feedback_weight=tuned_weights["feedback"],
    )
    write_settings_file(updated, output_path)
    print(f"Preview config with tuned weights written to {output_path}")


if __name__ == "__main__":
    main()
