"""Configuration utilities for the agentic trader."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

try:  # Optional dependency; fallback parser works for simple key/value pairs.
    import yaml  # type: ignore
except Exception:  # pragma: no cover - yaml is optional
    yaml = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_DATA_SOURCES: List[str] = ["M1", "M5", "M15", "H1", "H4", "D1"]


def _fallback_parse(text: str) -> Dict[str, Any]:
    data: Dict[str, Any] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip().strip("\"')")
        key = key.strip()
        if value.lower() in {"true", "false"}:
            parsed: Any = value.lower() == "true"
        else:
            try:
                parsed = int(value)
            except ValueError:
                try:
                    parsed = float(value)
                except ValueError:
                    parsed = value
        data[key] = parsed
    return data


@dataclass
class Settings:
    symbol: str
    lookback_days: int = 14
    similar_days: int = 5
    heat_threshold: float = 0.6
    max_recent_plans: int = 10
    momentum_weight: float = 0.45
    volatility_weight: float = 0.25
    regime_weight: float = 1.0
    results_weight: float = 0.4
    feedback_weight: float = 1.0
    news_weight: float = 0.2
    social_weight: float = 0.18
    social_volume_weight: float = 0.05
    data_sources: List[str] = field(default_factory=lambda: list(DEFAULT_DATA_SOURCES))

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Settings":
        return cls(
            symbol=str(data.get("symbol", "BTCUSD")),
            lookback_days=int(data.get("lookback_days", 14)),
            similar_days=int(data.get("similar_days", 5)),
            heat_threshold=float(data.get("heat_threshold", 0.6)),
            max_recent_plans=int(data.get("max_recent_plans", 10)),
            momentum_weight=float(data.get("momentum_weight", 0.45)),
            volatility_weight=float(data.get("volatility_weight", 0.25)),
            regime_weight=float(data.get("regime_weight", 1.0)),
            results_weight=float(data.get("results_weight", 0.4)),
            feedback_weight=float(data.get("feedback_weight", 1.0)),
            news_weight=float(data.get("news_weight", 0.2)),
            social_weight=float(data.get("social_weight", 0.18)),
            social_volume_weight=float(data.get("social_volume_weight", 0.05)),
            data_sources=_parse_data_sources(data.get("data_sources")),
        )


def load_settings(path: Path | None = None) -> Settings:
    config_path = path or DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    text = config_path.read_text()
    if yaml is not None:
        data = yaml.safe_load(text) or {}
    else:  # pragma: no cover - simple fallback for environments without PyYAML
        data = _fallback_parse(text)
    if not isinstance(data, dict):
        raise ValueError("Invalid configuration content")
    return Settings.from_dict(data)


def _parse_data_sources(raw_value: Any) -> List[str]:
    if raw_value is None:
        return list(DEFAULT_DATA_SOURCES)
    if isinstance(raw_value, str):
        candidates = [part.strip() for part in raw_value.split(",")]
    elif isinstance(raw_value, (list, tuple, set)):
        candidates = [str(entry).strip() for entry in raw_value]
    else:
        return list(DEFAULT_DATA_SOURCES)
    normalized = [entry for entry in candidates if entry]
    return normalized or list(DEFAULT_DATA_SOURCES)
