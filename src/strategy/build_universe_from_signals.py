from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build_universe_from_signals(input_path: Path, output_path: Path, ticker_column: str = "ticker") -> pd.DataFrame:
    signals = pd.read_csv(input_path)
    if ticker_column not in signals.columns:
        raise ValueError(f"{input_path} is missing required column: {ticker_column}")

    tickers = (
        signals[ticker_column]
        .dropna()
        .astype(str)
        .str.upper()
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )
    out = pd.DataFrame({"symbol": tickers})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a ticker universe CSV from sentiment signals.")
    parser.add_argument("--input", required=True, help="Sentiment signals CSV.")
    parser.add_argument("--output", required=True, help="Universe CSV to write.")
    parser.add_argument("--ticker-column", default="ticker", help="Ticker column name in the input CSV.")
    args = parser.parse_args()

    out = build_universe_from_signals(Path(args.input), Path(args.output), ticker_column=args.ticker_column)
    print(f"wrote {len(out)} tickers to {args.output}")


if __name__ == "__main__":
    main()
