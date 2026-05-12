from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .sentiment import SentimentSignal


DEFAULT_MODEL = "ProsusAI/finbert"
LABEL_TO_SCORE = {
    "positive": 1.0,
    "neutral": 0.0,
    "negative": -1.0,
}


def extract_file(
    *,
    input_path: Path,
    output_path: Path,
    model_name: str = DEFAULT_MODEL,
    max_events: int | None = None,
    chunk_chars: int = 2500,
) -> pd.DataFrame:
    events = pd.read_csv(input_path)
    required = {"ticker", "date", "event_type", "text"}
    missing = sorted(required - set(events.columns))
    if missing:
        raise ValueError(f"{input_path} is missing required columns: {missing}")
    if max_events:
        events = events.head(max_events)

    classifier = load_classifier(model_name)
    rows = []
    for i, row in events.iterrows():
        ticker = str(row["ticker"]).upper()
        date = str(row["date"])
        event_type = str(row["event_type"])
        source_id = str(row.get("source_id", ""))
        text = str(row["text"])
        result = classify_text(classifier, text, chunk_chars=chunk_chars)
        rows.append(
            SentimentSignal(
                ticker=ticker,
                date=date,
                event_type=event_type,
                sentiment_score=result["sentiment_score"],
                confidence=result["confidence"],
                horizon="1q",
                positive_drivers=[],
                negative_drivers=[],
                summary=result["summary"],
                source_id=source_id,
            ).model_dump()
        )
        print(f"[{i + 1}/{len(events)}] {ticker} {date} {result['label']} {result['confidence']:.3f}")

    out = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    print(f"wrote {output_path}")
    print(f"signals: {len(out)}")
    return out


def load_classifier(model_name: str):
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError("transformers is not installed. Run: py -m pip install -e .") from exc
    return pipeline("text-classification", model=model_name, tokenizer=model_name, truncation=True)


def classify_text(classifier, text: str, chunk_chars: int) -> dict:
    chunks = chunk_text(text, chunk_chars)
    predictions = classifier(chunks)
    scores = []
    confidences = []
    labels = []
    for pred in predictions:
        label = str(pred["label"]).lower()
        confidence = float(pred["score"])
        score = LABEL_TO_SCORE.get(label, 0.0)
        scores.append(score * confidence)
        confidences.append(confidence)
        labels.append(label)

    if not scores:
        return {"sentiment_score": 0.0, "confidence": 0.0, "label": "neutral", "summary": "No usable text."}

    weighted_score = sum(scores) / len(scores)
    avg_confidence = sum(confidences) / len(confidences)
    final_label = score_to_label(weighted_score)
    return {
        "sentiment_score": max(-1.0, min(1.0, weighted_score)),
        "confidence": max(0.0, min(1.0, avg_confidence)),
        "label": final_label,
        "summary": f"FinBERT classified {len(chunks)} chunk(s) as {label_counts(labels)}; aggregate={final_label}.",
    }


def chunk_text(text: str, chunk_chars: int) -> list[str]:
    clean = " ".join(str(text).split())
    if not clean:
        return []
    if chunk_chars <= 0:
        return [clean]
    return [clean[i : i + chunk_chars] for i in range(0, len(clean), chunk_chars)]


def score_to_label(score: float) -> str:
    if score > 0.15:
        return "positive"
    if score < -0.15:
        return "negative"
    return "neutral"


def label_counts(labels: list[str]) -> str:
    counts = {label: labels.count(label) for label in sorted(set(labels))}
    return ", ".join(f"{label}={count}" for label, count in counts.items())


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract sentiment signals locally with FinBERT.")
    parser.add_argument("--input", required=True, help="CSV with ticker,date,event_type,text,source_id columns.")
    parser.add_argument("--output", default="data/sentiment/finbert_sentiment_signals.csv", help="Output sentiment CSV.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face FinBERT model name.")
    parser.add_argument("--max-events", type=int, default=None, help="Limit event count for testing.")
    parser.add_argument("--chunk-chars", type=int, default=2500, help="Character chunk size for long text.")
    args = parser.parse_args()

    extract_file(
        input_path=Path(args.input),
        output_path=Path(args.output),
        model_name=args.model,
        max_events=args.max_events,
        chunk_chars=args.chunk_chars,
    )


if __name__ == "__main__":
    main()

