"""Local market data synthesis and snapshot utilities."""
from __future__ import annotations

import csv
import hashlib
import random
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List

from .config import PROJECT_ROOT
from .memory import MemoryStore


class MarketDataProvider:
    """Generates market snapshots using local CSV data before falling back."""

    def __init__(self, memory: MemoryStore, data_dir: Path | None = None) -> None:
        self.memory = memory
        self.data_dir = data_dir or PROJECT_ROOT / "data" / "market_data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, List[Dict[str, object]]] = {}

    def get_market_snapshot(self, symbol: str, analysis_date: date, lookback_days: int) -> Dict[str, object]:
        self._sync_local_history(symbol)
        records = sorted(
            self.memory.filter_by_symbol("market_regimes", symbol),
            key=lambda r: r.get("date", ""),
        )
        date_str = analysis_date.isoformat()
        snapshot = next((r for r in records if r.get("date") == date_str), None)
        today = datetime.now(timezone.utc).date()
        realtime = analysis_date >= today
        source = (snapshot or {}).get("source", "synthetic")
        should_refresh = snapshot is None or (realtime and source != "local_csv")
        if should_refresh:
            snapshot = self._synthesize_snapshot(symbol, analysis_date, records, deterministic=not realtime)
            self.memory.upsert(
                "market_regimes",
                lambda r: r.get("symbol") == symbol and r.get("date") == date_str,
                snapshot,
            )
            records = [r for r in records if r.get("date") != date_str]
            records.append(snapshot)
            records = sorted(records, key=lambda r: r.get("date", ""))
        lookback = [r for r in records if r.get("date", "") <= date_str][-lookback_days:]
        closes = [entry["close"] for entry in lookback]
        snapshot["lookback"] = lookback
        snapshot["avg_close"] = mean(closes) if closes else snapshot["close"]
        snapshot["close_stdev"] = pstdev(closes) if len(closes) > 1 else 0.0
        snapshot["volatility"] = snapshot.get("volatility", 0.04)
        snapshot["lookback_days"] = len(lookback)
        return snapshot

    def _synthesize_snapshot(
        self, symbol: str, analysis_date: date, records: List[Dict[str, object]], deterministic: bool
    ) -> Dict[str, object]:
        last_close = records[-1]["close"] if records else 25000.0
        if deterministic:
            seed = int(hashlib.sha256(f"{symbol}-{analysis_date.isoformat()}".encode()).hexdigest()[:8], 16)
            rng = random.Random(seed)
        else:
            rng = random.Random()
        drift = rng.uniform(-0.025, 0.025)
        close = round(last_close * (1 + drift), 2)
        high = round(close * (1 + abs(rng.uniform(0.001, 0.01))), 2)
        low = round(close * (1 - abs(rng.uniform(0.001, 0.01))), 2)
        volume = round(rng.uniform(50_000, 150_000), 2)
        volatility = min(0.25, max(0.02, abs(drift) * 4 + rng.uniform(0.0, 0.03)))
        range_position = rng.random()
        compare_window = min(5, len(records))
        reference_close = records[-compare_window]["close"] if compare_window else last_close
        momentum = (close - reference_close) / reference_close if reference_close else 0.0
        trend = "bull" if momentum > 0.002 else "bear" if momentum < -0.002 else "range"
        regime = f"{trend}_vol_{'high' if volatility > 0.1 else 'low'}"
        timestamp = datetime.now(timezone.utc).isoformat()
        return {
            "symbol": symbol,
            "date": analysis_date.isoformat(),
            "close": close,
            "high": max(close, high),
            "low": min(close, low),
            "volume": volume,
            "volatility": round(volatility, 4),
            "momentum": round(momentum, 4),
            "range_position": round(range_position, 4),
            "trend": trend,
            "regime_label": regime,
            "generated_at": timestamp,
            "source": "synthetic",
        }

    def _sync_local_history(self, symbol: str) -> None:
        local_records = self._load_local_history(symbol)
        if not local_records:
            return
        existing_dates = {
            entry.get("date")
            for entry in self.memory.filter_by_symbol("market_regimes", symbol)
        }
        for record in local_records:
            if record.get("date") not in existing_dates:
                self.memory.append("market_regimes", record)
                existing_dates.add(record.get("date"))

    def _load_local_history(self, symbol: str) -> List[Dict[str, object]]:
        if symbol in self._cache:
            return self._cache[symbol]
        path = self.data_dir / f"{symbol}.csv"
        if not path.exists():
            self._cache[symbol] = []
            return []
        with path.open() as handle:
            reader = csv.DictReader(handle)
            rows = [row for row in reader if row.get("date")]
        rows.sort(key=lambda r: r["date"])
        history: List[Dict[str, object]] = []
        prev_close = None
        for row in rows:
            try:
                close = float(row.get("close", 0.0))
                high = float(row.get("high", close))
                low = float(row.get("low", close))
                volume = float(row.get("volume", 0.0))
                date_str = row["date"]
            except (TypeError, ValueError, KeyError):
                continue
            momentum = (close - prev_close) / prev_close if prev_close else 0.0
            volatility = abs(high - low) / close if close else 0.0
            price_range = max(high - low, 1e-6)
            range_position = (close - low) / price_range
            trend = "bull" if momentum > 0.002 else "bear" if momentum < -0.002 else "range"
            regime = f"{trend}_vol_{'high' if volatility > 0.1 else 'low'}"
            record = {
                "symbol": symbol,
                "date": date_str,
                "close": round(close, 2),
                "high": round(high, 2),
                "low": round(low, 2),
                "volume": volume,
                "volatility": round(volatility, 4),
                "momentum": round(momentum, 4),
                "range_position": round(range_position, 4),
                "trend": trend,
                "regime_label": regime,
                "generated_at": f"{date_str}T00:00:00",
                "source": "local_csv",
            }
            history.append(record)
            prev_close = close
        self._cache[symbol] = history
        return history
