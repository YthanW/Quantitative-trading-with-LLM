from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_DATASET = "BUILDERlym/STRUX-Transcripts"


def build_strux_events(
    *,
    output_path: Path,
    dataset_name: str = DEFAULT_DATASET,
    split: str = "test",
    max_events: int | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_text_chars: int | None = 60000,
) -> pd.DataFrame:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("datasets is not installed. Run: py -m pip install -e .") from exc

    dataset = load_dataset(dataset_name, split=split)
    rows = []
    for i, item in enumerate(dataset):
        if max_events and len(rows) >= max_events:
            break
        row = strux_item_to_event(item, max_text_chars=max_text_chars)
        if row is None:
            continue
        dt = pd.Timestamp(row["date"])
        if start_date and dt < pd.Timestamp(start_date):
            continue
        if end_date and dt > pd.Timestamp(end_date):
            continue
        rows.append(row)

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["date", "ticker", "source_id"]).drop_duplicates("source_id")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    print(f"wrote {output_path}")
    print(f"events: {len(out)}")
    print(f"tickers: {out['ticker'].nunique() if not out.empty else 0}")
    return out


def strux_item_to_event(item: dict[str, Any], max_text_chars: int | None) -> dict | None:
    ticker = clean_scalar(first_present(item, ["ticker", "symbol"]))
    date = clean_scalar(first_present(item, ["date", "call_date", "fiscal_date"]))
    if not ticker or not date:
        return None

    prepared = stringify(first_present(item, ["prepared_remarks", "prepared remarks", "presentation"]))
    qa = stringify(first_present(item, ["questions_and_answers", "questions and answers", "qa"]))
    participants = stringify(first_present(item, ["participants"]))
    text_parts = []
    if participants:
        text_parts.append(f"Participants:\n{participants}")
    if prepared:
        text_parts.append(f"Prepared remarks:\n{prepared}")
    if qa:
        text_parts.append(f"Questions and answers:\n{qa}")
    text = "\n\n".join(text_parts).strip()
    if not text:
        text = stringify(first_present(item, ["text", "transcript"]))
    if not text:
        return None

    if max_text_chars and max_text_chars > 0 and len(text) > max_text_chars:
        text = text[:max_text_chars] + "\n\n[TRUNCATED]"

    label = clean_scalar(first_present(item, ["label", "rating", "investment_label"]))
    source_id = clean_scalar(first_present(item, ["id", "source_id"]))
    if not source_id:
        source_id = f"strux:{ticker}:{date}"

    return {
        "ticker": ticker.upper().replace(".", "-"),
        "date": pd.Timestamp(date).date().isoformat(),
        "event_type": "earnings_call",
        "source_id": source_id,
        "title": f"{ticker.upper()} earnings call transcript",
        "text": text,
        "provider": "strux",
        "dataset_label": label,
    }


def first_present(item: dict[str, Any], keys: list[str]) -> Any:
    for key in keys:
        if key in item and item[key] is not None:
            return item[key]
    return None


def clean_scalar(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(clean_scalar(v) for v in value if v is not None).strip()
    return str(value).strip()


def stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "\n".join(stringify(v) for v in value if v is not None)
    if isinstance(value, dict):
        return "\n".join(f"{k}: {stringify(v)}" for k, v in value.items())
    return str(value).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert STRUX Hugging Face transcripts into text events.")
    parser.add_argument("--output", default="data/text_events/strux_events.csv", help="Output text-event CSV.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Hugging Face dataset name.")
    parser.add_argument("--split", default="test", help="Dataset split.")
    parser.add_argument("--max-events", type=int, default=None, help="Limit events for smoke tests.")
    parser.add_argument("--start-date", default=None, help="Optional inclusive start date.")
    parser.add_argument("--end-date", default=None, help="Optional inclusive end date.")
    parser.add_argument("--max-text-chars", type=int, default=60000, help="Transcript truncation limit.")
    args = parser.parse_args()

    build_strux_events(
        output_path=Path(args.output),
        dataset_name=args.dataset,
        split=args.split,
        max_events=args.max_events,
        start_date=args.start_date,
        end_date=args.end_date,
        max_text_chars=args.max_text_chars,
    )


if __name__ == "__main__":
    main()

