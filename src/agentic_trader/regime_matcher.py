"""Find market days with similar regimes."""
from __future__ import annotations

from typing import Dict, List


class RegimeMatcher:
    def __init__(self) -> None:
        pass

    def find_similar_days(
        self,
        current_snapshot: Dict[str, float],
        history: List[Dict[str, float]],
        k: int,
    ) -> List[Dict[str, float]]:
        current_date = current_snapshot.get("date")
        candidates = [h for h in history if h.get("date") != current_date]
        if not candidates:
            return []

        def distance(entry: Dict[str, float]) -> float:
            return sum(
                abs(float(current_snapshot.get(key, 0.0)) - float(entry.get(key, 0.0)))
                for key in ("momentum", "volatility", "range_position")
            )

        ranked = sorted(candidates, key=distance)
        similar_days = []
        for entry in ranked[:k]:
            similar_days.append(
                {
                    "date": entry.get("date"),
                    "regime_label": entry.get("regime_label"),
                    "momentum": entry.get("momentum"),
                    "volatility": entry.get("volatility"),
                    "range_position": entry.get("range_position"),
                    "trend": entry.get("trend"),
                }
            )
        return similar_days
