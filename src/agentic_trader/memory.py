"""Persistence layer for the agent."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .config import PROJECT_ROOT


class MemoryStore:
    """Simple JSON-backed store that keeps agent state versioned in git."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self.base_dir = base_dir or PROJECT_ROOT / "memory"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.paths: Dict[str, Path] = {
            "market_regimes": self.base_dir / "market_regimes.json",
            "trade_plans": self.base_dir / "trade_plans.json",
            "trade_results": self.base_dir / "trade_results.json",
            "news_sentiment": self.base_dir / "news_sentiment.json",
            "user_feedback": self.base_dir / "user_feedback.json",
            "social_sentiment": self.base_dir / "social_sentiment.json",
            "phase_transitions": self.base_dir / "phase_transitions.json",
        }
        for path in self.paths.values():
            if not path.exists():
                path.write_text("[]\n")

    def load(self, name: str) -> List[Dict[str, Any]]:
        path = self.paths[name]
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            return []

    def save(self, name: str, records: List[Dict[str, Any]]) -> None:
        path = self.paths[name]
        path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n")

    def append(self, name: str, record: Dict[str, Any]) -> None:
        records = self.load(name)
        records.append(record)
        self.save(name, records)

    def upsert(self, name: str, predicate: Callable[[Dict[str, Any]], bool], record: Dict[str, Any]) -> None:
        records = self.load(name)
        for idx, existing in enumerate(records):
            if predicate(existing):
                records[idx] = record
                break
        else:
            records.append(record)
        self.save(name, records)

    def filter_by_symbol(self, name: str, symbol: str) -> List[Dict[str, Any]]:
        return [r for r in self.load(name) if r.get("symbol") == symbol]

    def get_latest(self, name: str, symbol: str) -> Optional[Dict[str, Any]]:
        records = self.filter_by_symbol(name, symbol)
        if not records:
            return None
        return sorted(records, key=lambda r: r.get("date", ""))[-1]
