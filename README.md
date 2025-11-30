# Agentic Trader

Agentic, context-engineering oriented trade assistant that keeps learning from local files. The agent analyses any symbol (e.g. BTCUSD) without hard-coding by reading `config/settings.yaml` or CLI arguments. It ingests synthetic market snapshots, searches for analogous regimes, folds in news sentiment, and references prior trade plans/results saved beneath `memory/`.

## Model context
The exact constraints and runtime guardrails for this model/agent are tracked in `docs/model_context.md`. Check that document before extending the workflow so any future automations inherit the same instructions and sandbox expectations.

## Project layout
```
agentic_trader/
  config/settings.yaml         # Default settings (symbol, lookback, thresholds)
  memory/                      # JSON stores tracked by git
    market_regimes.json        # Daily regime features per symbol
    trade_plans.json           # Logged trade plans with context
    trade_results.json         # Placeholder for human-input evaluation of plans
    news_sentiment.json        # News & macro sentiment summaries
    social_sentiment.json      # Aggregated SNS/X chatter sentiment
    user_feedback.json         # Qualitative ratings provided by humans
  src/agentic_trader/          # Agent modules
  data/                        # Human-managed inputs
    market_data/{symbol}.csv   # OHLCV history per symbol
    news/{symbol}.json         # News sentiment time-series per symbol
    social/{symbol}.jsonl      # Raw SNS/X posts (one JSON object per line)
```

## Usage
From the repo root:
```bash
PYTHONPATH=src python3 -m agentic_trader --symbol ETHUSD --news-polarity up --news-strength 0.65
```
Arguments:
- `--symbol` (optional) overrides the default symbol in `settings.yaml`.
- `--date` allows backfilling a specific day (`YYYY-MM-DD`).
- `--news-*` flags let a human operator inject fresh sentiment data. Every run persists the sentiment and plan records for that symbol/date.

Key knobs in `config/settings.yaml`:
- `heat_threshold`, `lookback_days`, `similar_days`, `max_recent_plans`
- `news_weight`, `social_weight`, `social_volume_weight` — adjust how curated news, social scores, and raw social chatter volume influence the heat score without touching code.
- `data_sources` — ordered list of timeframes (defaults to `M1` through `D1`) to keep the dataset selection explicit when wiring a live feed.

By default the CLI now loops until a trade signal (heat) is detected, emitting a red alert when timing is favorable. Use `--run-once` to execute a single evaluation, or `--keep-looping` if you want to continue monitoring even after a signal has appeared.

The CLI prints a short temperature summary, whether heat exists, and—only when heat exceeds the configured threshold—a single JSON trade scenario. When a CSV named after the symbol lives under `data/market_data/`, that OHLCV stream is used instead of synthetic data. Likewise, `data/news/{symbol}.json` provides date-indexed sentiment overrides (array of objects with `date`, `polarity`, `strength`, `risk_sentiment`, `notes`). All generated plans are saved to `memory/trade_plans.json` for future analysis. The agent **never** sends orders; it only recommends scenarios.
### Incorporating SNS/X chatter
Drop JSON Lines into `data/social/{symbol}.jsonl` to feed the agent with unstructured posts from X or other social feeds. Each line is a JSON object with at minimum `date` and `text`, plus optional metadata such as `engagement`, `bias`, or `sentiment`. A helper CLI makes it easy to normalize raw exports:
```bash
PYTHONPATH=src python3 -m agentic_trader.social_ingest \
  --symbol BTCUSD \
  --input data/social/raw_posts.jsonl \
  --dedupe
```
The script accepts JSON or JSONL input (straight from an API export), infers daily buckets, computes a simple engagement score, and appends normalized rows to `data/social/{symbol}.jsonl`. Use `--overwrite` to rebuild the target file or pass `--output` to direct the result elsewhere.
```json
{"date": "2025-11-29", "text": "BTC bears getting rekt, liquidity squeeze incoming", "engagement": 1500}
{"date": "2025-11-29", "text": "Eyeing profit-taking, possible dump soon", "engagement": 400}
```
The `SocialSentimentProvider` scores that chatter with simple lexical heuristics, weighting higher-engagement posts more heavily, surfaces the top keywords, and persists the rolled-up result to `memory/social_sentiment.json`. That signal is folded into the heat score alongside market structure, historical plans/results, and curated news sentiment.


### Loop cadence & alerts
The monitor re-evaluates repeatedly until heat shows up. When that happens you'll see a red "Trade timing reached" banner and the loop exits unless `--keep-looping` is supplied.

Run minute-by-minute monitoring with:
```bash
PYTHONPATH=src python3 -m agentic_trader --symbol BTCUSD --interval-seconds 60
```
Optional flags:
- `--run-once` runs a single evaluation with no looping.
- `--keep-looping` keeps the loop alive even after heat is detected.
- `--max-iterations N` stops the loop after N runs (otherwise it runs until heat or Ctrl+C).
- `--date YYYY-MM-DD` fixes the analysis date; omit it to re-evaluate with the current UTC date each loop.
Each iteration re-reads `memory/` JSONs, so heat scoring reflects the latest saved plans, results, and feedback.

## Updating results and learning loop
After a plan is executed manually, record its outcome:
```json
{
  "plan_id": "BTCUSD-2024-05-01-abc123",
  "symbol": "BTCUSD",
  "date": "2024-05-02",
  "outcome": "win",
  "pips": 240,
  "notes": "Partial profit hit"
}
```
Append such records to `memory/trade_results.json` and optional user ratings to `memory/user_feedback.json`. On the next run the agent reloads these files automatically to adjust its heat computation (rewarding winning streaks and penalizing weak feedback), enabling continual context-driven learning without retraining models.

## Development
- Extend `MarketDataProvider` to connect to actual feeds when available; it already isolates symbol/date handling.
- Add richer similarity metrics or integrate embeddings inside `regime_matcher.py`.
- Build a UI or scheduler that executes `PYTHONPATH=src python3 -m agentic_trader` per symbol daily, committing JSON deltas for transparent change tracking.
