"""Utility to normalize SNS/X feeds into the agent's social JSONL format."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .config import PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize raw SNS/X posts into data/social JSONL")
    parser.add_argument("--symbol", required=True, help="Target symbol, e.g. BTCUSD")
    parser.add_argument("--input", required=True, help="Path to JSON or JSONL file containing posts")
    parser.add_argument(
        "--output",
        default=None,
        help="Optional destination path (defaults to data/social/{symbol}.jsonl)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the destination file instead of appending/merging",
    )
    parser.add_argument(
        "--dedupe",
        action="store_true",
        help="Drop duplicates based on raw_id/date/text (default merges all)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    symbol = args.symbol.upper()
    src_path = Path(args.input)
    if not src_path.exists():
        raise FileNotFoundError(f"Input file not found: {src_path}")
    output_path = Path(args.output) if args.output else PROJECT_ROOT / "data" / "social" / f"{symbol}.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    entries = list(load_entries(src_path))
    normalized = [normalize_entry(symbol, src_path.name, entry) for entry in entries]
    if args.dedupe:
        normalized = list(dedupe_entries(normalized))
    if args.overwrite or not output_path.exists():
        write_jsonl(output_path, normalized)
        print(f"Wrote {len(normalized)} entries to {output_path}")
        return
    existing = list(load_entries(output_path))
    combined = existing + normalized
    if args.dedupe:
        combined = list(dedupe_entries(combined))
    write_jsonl(output_path, combined)
    print(f"Appended {len(normalized)} entries (total {len(combined)}) to {output_path}")


def load_entries(path: Path) -> Iterable[Dict[str, object]]:
    if not path.exists():
        return []
    if path.suffix == ".jsonl":
        with path.open() as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    yield payload
    else:
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:  # pragma: no cover - invalid input guard
            raise ValueError(f"Invalid JSON input: {path}") from exc
        if isinstance(data, list):
            for entry in data:
                if isinstance(entry, dict):
                    yield entry
        elif isinstance(data, dict):
            yield data


def normalize_entry(symbol: str, source_name: str, entry: Dict[str, object]) -> Dict[str, object]:
    text = str(entry.get("text") or entry.get("content") or "").strip()
    timestamp = _extract_timestamp(entry)
    date_str = timestamp.date().isoformat()
    likes = _coerce_number(entry.get("likes"))
    reposts = _coerce_number(entry.get("reposts") or entry.get("retweets"))
    replies = _coerce_number(entry.get("replies"))
    quotes = _coerce_number(entry.get("quotes"))
    engagement = float(entry.get("engagement") or likes + reposts + replies + quotes or 1.0)
    bias = entry.get("bias") or entry.get("label") or ""
    sentiment = entry.get("sentiment") or ""
    normalized = {
        "symbol": symbol,
        "date": date_str,
        "text": text,
        "engagement": max(1.0, float(engagement)),
        "bias": str(bias).lower() if bias else "",
        "sentiment": str(sentiment).lower() if sentiment else "",
        "raw_id": entry.get("id") or entry.get("tweet_id") or entry.get("post_id"),
        "source": source_name,
    }
    return normalized


def _extract_timestamp(entry: Dict[str, object]) -> datetime:
    raw = entry.get("timestamp") or entry.get("created_at") or entry.get("date")
    if isinstance(raw, (int, float)):
        return datetime.utcfromtimestamp(float(raw))
    if isinstance(raw, str):
        for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
            try:
                parsed = datetime.strptime(raw, fmt)
                if parsed.tzinfo:
                    return parsed.astimezone(timezone.utc).replace(tzinfo=None)
                return parsed
            except ValueError:
                continue
    return datetime.utcnow()


def _coerce_number(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def dedupe_entries(entries: Iterable[Dict[str, object]]) -> Iterable[Dict[str, object]]:
    seen = set()
    for entry in entries:
        key = entry.get("raw_id") or (entry.get("date"), entry.get("text"))
        if key in seen:
            continue
        seen.add(key)
        yield entry


def write_jsonl(path: Path, rows: List[Dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
