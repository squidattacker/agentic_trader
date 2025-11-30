"""Load and score unstructured social/SNS posts for sentiment."""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

from .config import PROJECT_ROOT
from .memory import MemoryStore


class SocialSentimentProvider:
    """Converts loose social chatter (SNS/X posts) into daily sentiment."""

    POSITIVE_TOKENS = {
        "moon",
        "pump",
        "bull",
        "bullish",
        "long",
        "breakout",
        "rally",
        "bid",
        "squeeze",
        "accumulate",
        "strong",
        "rocket",
        "green",
        "support",
    }
    NEGATIVE_TOKENS = {
        "dump",
        "sell",
        "bear",
        "bearish",
        "short",
        "crash",
        "panic",
        "bleed",
        "rekt",
        "liquidation",
        "fear",
        "resistance",
        "doom",
    }
    STOPWORDS = {
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "when",
        "from",
        "about",
        "just",
        "into",
        "will",
        "have",
        "your",
        "our",
        "they",
        "what",
        "still",
        "over",
    }
    DEFAULT_ENTRY = {
        "symbol": "",
        "date": "",
        "polarity": "neutral",
        "strength": 0.15,
        "score": 0.0,
        "mention_volume": 0,
        "volume_score": 0.0,
        "top_keywords": [],
        "notes": "no social data",
        "source": "social_default",
    }

    def __init__(self, memory: MemoryStore, data_dir: Path | None = None) -> None:
        self.memory = memory
        self.data_dir = data_dir or PROJECT_ROOT / "data" / "social"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, List[Dict[str, object]]] = {}

    def get_sentiment(self, symbol: str, analysis_date: date) -> Dict[str, object]:
        date_str = analysis_date.isoformat()
        cached = self._lookup_memory(symbol, date_str)
        if cached:
            return cached
        posts = [p for p in self._load_posts(symbol) if p.get("date") == date_str]
        if posts:
            summary = self._summarize(symbol, date_str, posts)
            self.memory.upsert(
                "social_sentiment",
                lambda r: r.get("symbol") == symbol and r.get("date") == date_str,
                summary,
            )
            return summary
        fallback = self.memory.get_latest("social_sentiment", symbol)
        if fallback:
            entry = {**fallback, "date": date_str}
        else:
            entry = {**self.DEFAULT_ENTRY, "symbol": symbol, "date": date_str}
        self.memory.upsert(
            "social_sentiment",
            lambda r: r.get("symbol") == symbol and r.get("date") == date_str,
            entry,
        )
        return entry

    def _lookup_memory(self, symbol: str, date_str: str) -> Optional[Dict[str, object]]:
        for entry in self.memory.filter_by_symbol("social_sentiment", symbol):
            if entry.get("date") == date_str:
                return entry
        return None

    def _load_posts(self, symbol: str) -> List[Dict[str, object]]:
        if symbol in self._cache:
            return self._cache[symbol]
        path_jsonl = self.data_dir / f"{symbol}.jsonl"
        path_json = self.data_dir / f"{symbol}.json"
        entries: List[Dict[str, object]] = []
        if path_jsonl.exists():
            entries.extend(self._read_jsonl(path_jsonl))
        elif path_json.exists():
            try:
                raw = json.loads(path_json.read_text())
                if isinstance(raw, list):
                    entries.extend([r for r in raw if isinstance(r, dict)])
            except json.JSONDecodeError:
                entries = []
        self._cache[symbol] = entries
        return entries

    def _read_jsonl(self, path: Path) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        with path.open() as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict) and payload.get("date"):
                    rows.append(payload)
        return rows

    def _summarize(self, symbol: str, date_str: str, posts: List[Dict[str, object]]) -> Dict[str, object]:
        keywords = Counter()
        total_weight = 0.0
        weighted_score = 0.0
        top_post = None
        top_weight = -1.0
        for post in posts:
            text = str(post.get("text", ""))
            weight = float(post.get("engagement", 1.0))
            weight = max(1.0, weight)
            total_weight += weight
            score = self._score_text(text, post)
            weighted_score += score * weight
            keywords.update(self._extract_keywords(text))
            if weight > top_weight:
                top_weight = weight
                top_post = text.strip()
        avg_score = weighted_score / total_weight if total_weight else 0.0
        polarity = "up" if avg_score > 0.05 else "down" if avg_score < -0.05 else "neutral"
        strength = min(1.0, abs(avg_score))
        mention_volume = len(posts)
        volume_score = min(1.0, mention_volume / 20.0)
        top_keywords = [word for word, _ in keywords.most_common(5)]
        return {
            "symbol": symbol,
            "date": date_str,
            "polarity": polarity,
            "strength": round(strength, 3),
            "score": round(avg_score, 3),
            "mention_volume": mention_volume,
            "volume_score": round(volume_score, 3),
            "top_keywords": top_keywords,
            "notes": top_post or "",
            "source": "social_stream",
        }

    def _score_text(self, text: str, post: Dict[str, object]) -> float:
        lowered = text.lower()
        positive_hits = sum(lowered.count(token) for token in self.POSITIVE_TOKENS)
        negative_hits = sum(lowered.count(token) for token in self.NEGATIVE_TOKENS)
        total_hits = positive_hits + negative_hits
        if total_hits == 0:
            base = 0.0
        else:
            base = (positive_hits - negative_hits) / max(1, total_hits)
        hint = str(post.get("bias", "")).lower() or str(post.get("sentiment", "")).lower()
        if hint in {"bull", "bullish", "long"}:
            base += 0.4
        elif hint in {"bear", "bearish", "short"}:
            base -= 0.4
        if "?" in text and total_hits == 0:
            base *= 0.5
        return max(-1.0, min(1.0, base))

    def _extract_keywords(self, text: str) -> List[str]:
        tokens = re.findall(r"[a-zA-Z0-9#]{3,}", text.lower())
        return [t for t in tokens if t not in self.STOPWORDS]
