from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class MarketData:
    prices: pd.DataFrame
    fundamentals: pd.DataFrame


PRICE_COLUMNS = {"date", "ticker", "close"}
FUNDAMENTAL_COLUMNS = {
    "date",
    "ticker",
    "industry",
    "pb_ratio",
    "pe_ratio",
    "dividend_yield",
    "current_assets",
    "current_liabilities",
    "total_assets",
    "total_liabilities",
    "roe_t1",
    "roe_t2",
    "roe_t3",
}


def load_csv_data(prices_path: str | Path, fundamentals_path: str | Path) -> MarketData:
    prices = pd.read_csv(prices_path, parse_dates=["date"])
    fundamentals = pd.read_csv(fundamentals_path, parse_dates=["date"])

    _require_columns(prices, PRICE_COLUMNS, "prices")
    _require_columns(fundamentals, FUNDAMENTAL_COLUMNS, "fundamentals")

    prices = prices.sort_values(["date", "ticker"]).reset_index(drop=True)
    fundamentals = fundamentals.sort_values(["date", "ticker"]).reset_index(drop=True)

    return MarketData(prices=prices, fundamentals=fundamentals)


def _require_columns(df: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = sorted(columns - set(df.columns))
    if missing:
        raise ValueError(f"{name} data is missing columns: {missing}")

