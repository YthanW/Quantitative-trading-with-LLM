import pandas as pd

from src.strategy.sentiment import aggregate_sentiment, load_sentiment_signals


def test_aggregate_sentiment_uses_confidence_weighted_window():
    sentiment = pd.DataFrame(
        [
            {"ticker": "AAPL", "date": "2025-03-20", "sentiment_score": 0.8, "confidence": 0.5, "event_type": "news"},
            {"ticker": "AAPL", "date": "2025-03-25", "sentiment_score": -0.2, "confidence": 1.0, "event_type": "news"},
            {"ticker": "MSFT", "date": "2024-01-01", "sentiment_score": 1.0, "confidence": 1.0, "event_type": "news"},
        ]
    )
    sentiment["date"] = pd.to_datetime(sentiment["date"])

    out = aggregate_sentiment(sentiment, ["AAPL", "MSFT"], "2025-04-01", lookback_days=90)

    aapl = out[out["ticker"] == "AAPL"].iloc[0]
    msft = out[out["ticker"] == "MSFT"].iloc[0]
    assert round(aapl["sentiment_signal"], 4) == 0.1
    assert aapl["sentiment_event_count"] == 2
    assert msft["sentiment_signal"] == 0.0
    assert msft["sentiment_event_count"] == 0


def test_load_sentiment_signals_validates_and_normalizes(tmp_path):
    path = tmp_path / "signals.csv"
    pd.DataFrame(
        [
            {
                "ticker": "aapl",
                "date": "2025-01-01",
                "event_type": "news",
                "sentiment_score": 2.0,
                "confidence": -1.0,
            }
        ]
    ).to_csv(path, index=False)

    out = load_sentiment_signals(path)

    assert out.iloc[0]["ticker"] == "AAPL"
    assert out.iloc[0]["sentiment_score"] == 1.0
    assert out.iloc[0]["confidence"] == 0.0
