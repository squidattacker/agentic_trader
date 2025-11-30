"""Agent implementation that ties together all modules."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, Optional
from uuid import uuid4

from .config import Settings
from .market_data import MarketDataProvider
from .memory import MemoryStore
from .news import NewsSentimentProvider
from .regime_matcher import RegimeMatcher
from .social import SocialSentimentProvider
from .trade_history import build_trade_context


@dataclass
class AgentOutput:
    temperature_summary: str
    heat_score: float
    has_heat: bool
    plan: Optional[Dict[str, object]]

    def to_dict(self) -> Dict[str, object]:
        return {
            "temperature_summary": self.temperature_summary,
            "heat_score": self.heat_score,
            "has_heat": self.has_heat,
            "plan": self.plan,
        }


class TradeAgent:
    def __init__(self, settings: Settings, memory: MemoryStore) -> None:
        self.settings = settings
        self.memory = memory
        self.market = MarketDataProvider(memory)
        self.matcher = RegimeMatcher()
        self.news = NewsSentimentProvider(memory)
        self.social = SocialSentimentProvider(memory)

    def run(
        self,
        symbol: str,
        analysis_date: date,
        news_overrides: Optional[Dict[str, str]] = None,
    ) -> AgentOutput:
        snapshot = self.market.get_market_snapshot(symbol, analysis_date, self.settings.lookback_days)
        history = snapshot.get("lookback", [])
        similar_days = self.matcher.find_similar_days(snapshot, history, self.settings.similar_days)
        sentiment = self.news.get_sentiment(symbol, analysis_date, overrides=news_overrides)
        social_sentiment = self.social.get_sentiment(symbol, analysis_date)
        trade_context = build_trade_context(symbol, self.memory, self.settings.max_recent_plans)
        heat_score = self._compute_heat(snapshot, similar_days, sentiment, social_sentiment, trade_context)
        has_heat = heat_score >= self.settings.heat_threshold
        summary = self._describe_temperature(snapshot, sentiment, social_sentiment, heat_score, similar_days)
        plan_payload = None
        if has_heat:
            plan_payload = self._generate_plan(
                symbol,
                analysis_date,
                snapshot,
                heat_score,
                sentiment,
                similar_days,
                social_sentiment,
            )
        return AgentOutput(summary, round(heat_score, 3), has_heat, plan_payload)

    def _compute_heat(
        self,
        snapshot: Dict[str, float],
        similar_days: Optional[list],
        sentiment: Dict[str, object],
        social_sentiment: Dict[str, object],
        trade_context: Dict[str, object],
    ) -> float:
        return self._compute_heat_components(snapshot, similar_days, sentiment, social_sentiment, trade_context)[
            "heat"
        ]

    def _compute_heat_components(
        self,
        snapshot: Dict[str, float],
        similar_days: Optional[list],
        sentiment: Dict[str, object],
        social_sentiment: Dict[str, object],
        trade_context: Dict[str, object],
    ) -> Dict[str, float]:
        momentum = abs(float(snapshot.get("momentum", 0.0)))
        volatility = float(snapshot.get("volatility", 0.0))
        sentiment_bias = float(sentiment.get("strength", 0.0))
        if sentiment.get("polarity") == "down":
            sentiment_bias *= -1
        elif sentiment.get("polarity") == "neutral":
            sentiment_bias *= 0.3
        regime_bias = 0.0
        if similar_days:
            aligned = sum(1 for d in similar_days if d.get("trend") == snapshot.get("trend"))
            regime_bias = aligned / max(1, len(similar_days)) * 0.3
        social_score = float(social_sentiment.get("score", 0.0))
        social_volume = float(social_sentiment.get("volume_score", 0.0))

        # Prior trade history should only sway the score when actual data exists.
        result_bias = 0.0
        if trade_context.get("recent_results"):
            win_rate = float(trade_context.get("win_rate", 0.0))
            result_bias = win_rate - 0.5

        feedback_bias = 0.0
        if trade_context.get("user_feedback"):
            avg_feedback = float(trade_context.get("avg_feedback", 0.0))
            feedback_bias = (avg_feedback - 3.0) / 10.0
        components = {
            "momentum": self.settings.momentum_weight * momentum,
            "volatility": self.settings.volatility_weight * volatility,
            "news": self.settings.news_weight * sentiment_bias,
            "social": self.settings.social_weight * social_score,
            "social_volume": self.settings.social_volume_weight * social_volume,
            "regime": self.settings.regime_weight * regime_bias,
            "results": self.settings.results_weight * result_bias,
            "feedback": self.settings.feedback_weight * feedback_bias,
        }
        raw_heat = sum(components.values())
        components["raw_heat"] = raw_heat
        components["heat"] = max(0.0, min(1.5, raw_heat))
        return components

    def _describe_temperature(
        self,
        snapshot: Dict[str, float],
        sentiment: Dict[str, object],
        social_sentiment: Dict[str, object],
        heat_score: float,
        similar_days,
    ) -> str:
        trend = snapshot.get("trend")
        sentiment_text = f"news {sentiment.get('polarity')} with strength {sentiment.get('strength')}"
        social_text = (
            f"social {social_sentiment.get('polarity')} score {social_sentiment.get('score')}"
            if social_sentiment
            else "social neutral"
        )
        similar_text = f"{len(similar_days)} similar days agree" if similar_days else "no analog days"
        return (
            f"Trend {trend}, volatility {snapshot.get('volatility'):.3f}, {sentiment_text}, {social_text}, {similar_text}. "
            f"Heat={heat_score:.2f}"
        )

    def _generate_plan(
        self,
        symbol: str,
        analysis_date: date,
        snapshot: Dict[str, float],
        heat_score: float,
        sentiment: Dict[str, object],
        similar_days,
        social_sentiment: Dict[str, object],
    ) -> Dict[str, object]:
        direction = "long" if snapshot.get("momentum", 0.0) >= 0 else "short"
        entry = float(snapshot.get("close", 0.0))
        atr = max(snapshot.get("close_stdev", 0.0), snapshot.get("volatility", 0.0) * entry)
        atr = atr if atr > 0 else entry * 0.01
        risk_multiple = 1.5
        target_multiple = 2.4
        stop = entry - risk_multiple * atr if direction == "long" else entry + risk_multiple * atr
        target = entry + target_multiple * atr if direction == "long" else entry - target_multiple * atr
        plan_id = f"{symbol}-{analysis_date.isoformat()}-{uuid4().hex[:6]}"
        plan = {
            "plan_id": plan_id,
            "symbol": symbol,
            "date": analysis_date.isoformat(),
            "direction": direction,
            "entry": round(entry, 2),
            "stop": round(stop, 2),
            "target": round(target, 2),
            "confidence": round(min(0.99, max(0.1, heat_score)), 2),
            "context": {
                "trend": snapshot.get("trend"),
                "volatility": snapshot.get("volatility"),
                "momentum": snapshot.get("momentum"),
                "news": sentiment,
                "similar_days": similar_days,
                "social": social_sentiment,
            },
        }
        self.memory.append(
            "trade_plans",
            {
                "symbol": symbol,
                "date": analysis_date.isoformat(),
                "heat_score": heat_score,
                "plan": plan,
            },
        )
        return plan
