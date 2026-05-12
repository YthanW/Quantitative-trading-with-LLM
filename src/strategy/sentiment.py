from __future__ import annotations

from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field


class SentimentSignal(BaseModel):
    ticker: str
    date: str
    event_type: str = Field(description="news, earnings_call, filing, analyst_note, or other")
    sentiment_score: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    horizon: str = "1q"
    positive_drivers: list[str] = Field(default_factory=list)
    negative_drivers: list[str] = Field(default_factory=list)
    summary: str = ""
    source_id: str = ""


SENTIMENT_COLUMNS = {
    "ticker",
    "date",
    "event_type",
    "sentiment_score",
    "confidence",
}


def load_sentiment_signals(path: str | Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()

    df = pd.read_csv(path, parse_dates=["date"])
    missing = sorted(SENTIMENT_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"sentiment signal data is missing columns: {missing}")

    df = df.copy()
    df["ticker"] = df["ticker"].astype(str).str.upper()
    df["sentiment_score"] = df["sentiment_score"].astype(float).clip(-1.0, 1.0)
    df["confidence"] = df["confidence"].astype(float).clip(0.0, 1.0)
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)


def aggregate_sentiment(
    sentiment: pd.DataFrame,
    tickers: list[str],
    as_of_date,
    lookback_days: int,
) -> pd.DataFrame:
    if sentiment is None or sentiment.empty or not tickers:
        return pd.DataFrame({"ticker": tickers, "sentiment_signal": 0.0, "sentiment_event_count": 0})

    as_of = pd.Timestamp(as_of_date)
    start = as_of - pd.Timedelta(days=lookback_days)
    ticker_set = set(tickers)
    window = sentiment[
        (sentiment["ticker"].isin(ticker_set))
        & (sentiment["date"] <= as_of)
        & (sentiment["date"] > start)
    ].copy()

    if window.empty:
        return pd.DataFrame({"ticker": tickers, "sentiment_signal": 0.0, "sentiment_event_count": 0})

    window["weighted_score"] = window["sentiment_score"] * window["confidence"]
    grouped = (
        window.groupby("ticker")
        .agg(
            sentiment_signal=("weighted_score", "mean"),
            sentiment_event_count=("weighted_score", "size"),
            sentiment_avg_confidence=("confidence", "mean"),
        )
        .reset_index()
    )
    out = pd.DataFrame({"ticker": tickers}).merge(grouped, on="ticker", how="left")
    out["sentiment_signal"] = out["sentiment_signal"].fillna(0.0)
    out["sentiment_event_count"] = out["sentiment_event_count"].fillna(0).astype(int)
    out["sentiment_avg_confidence"] = out["sentiment_avg_confidence"].fillna(0.0)
    return out

