"""News and event sentiment loader."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, Optional

from .config import PROJECT_ROOT
from .memory import MemoryStore


@dataclass
class Sentiment:
    symbol: str
    date: str
    polarity: str
    strength: float
    risk_sentiment: str
    notes: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "symbol": self.symbol,
            "date": self.date,
            "polarity": self.polarity,
            "strength": self.strength,
            "risk_sentiment": self.risk_sentiment,
            "notes": self.notes,
        }


class NewsSentimentProvider:
    DEFAULTS = Sentiment("", "", "neutral", 0.2, "neutral", "bootstrapped")

    def __init__(self, memory: MemoryStore, data_dir: Path | None = None) -> None:
        self.memory = memory
        self.data_dir = data_dir or PROJECT_ROOT / "data" / "news"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, list] = {}

    def get_sentiment(
        self,
        symbol: str,
        analysis_date: date,
        overrides: Optional[Dict[str, str]] = None,
    ) -> Dict[str, object]:
        date_str = analysis_date.isoformat()
        stored = None
        for entry in self.memory.filter_by_symbol("news_sentiment", symbol):
            if entry.get("date") == date_str:
                stored = entry
                break
        if overrides:
            stored = self._build_entry(symbol, date_str, overrides, fallback=stored)
            self.memory.upsert(
                "news_sentiment",
                lambda r: r.get("symbol") == symbol and r.get("date") == date_str,
                stored,
            )
            return stored
        if stored:
            return stored
        local_entry = self._lookup_local_news(symbol, date_str)
        if local_entry:
            self.memory.upsert(
                "news_sentiment",
                lambda r: r.get("symbol") == symbol and r.get("date") == date_str,
                local_entry,
            )
            return local_entry
        last = self.memory.get_latest("news_sentiment", symbol)
        fallback = self._build_entry(symbol, date_str, {}, fallback=last)
        self.memory.upsert(
            "news_sentiment",
            lambda r: r.get("symbol") == symbol and r.get("date") == date_str,
            fallback,
        )
        return fallback

    def _build_entry(
        self,
        symbol: str,
        date_str: str,
        overrides: Dict[str, str],
        fallback: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        base = fallback or self.DEFAULTS.to_dict()
        polarity = overrides.get("polarity", base.get("polarity", "neutral"))
        strength = float(overrides.get("strength", base.get("strength", 0.2)))
        risk_sentiment = overrides.get("risk_sentiment", base.get("risk_sentiment", "neutral"))
        notes = overrides.get("notes", base.get("notes", ""))
        return {
            "symbol": symbol,
            "date": date_str,
            "polarity": polarity,
            "strength": max(0.0, min(1.0, strength)),
            "risk_sentiment": risk_sentiment,
            "notes": notes,
        }

    def _lookup_local_news(self, symbol: str, date_str: str) -> Optional[Dict[str, object]]:
        entries = self._load_news(symbol)
        for entry in entries:
            if entry.get("date") == date_str:
                return {
                    "symbol": symbol,
                    "date": date_str,
                    "polarity": entry.get("polarity", "neutral"),
                    "strength": float(entry.get("strength", 0.2)),
                    "risk_sentiment": entry.get("risk_sentiment", "neutral"),
                    "notes": entry.get("notes", ""),
                    "source": "local_news",
                }
        return None

    def _load_news(self, symbol: str) -> list:
        if symbol in self._cache:
            return self._cache[symbol]
        path = self.data_dir / f"{symbol}.json"
        if not path.exists():
            self._cache[symbol] = []
            return []
        try:
            entries = json.loads(path.read_text())
        except json.JSONDecodeError:
            entries = []
        if not isinstance(entries, list):
            entries = []
        self._cache[symbol] = entries
        return entries
