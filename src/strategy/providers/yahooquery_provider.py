from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


class YahooQueryError(RuntimeError):
    """Raised when yahooquery data cannot be normalized for the strategy."""


@dataclass(frozen=True)
class YahooQueryClient:
    adj_ohlc: bool = True

    def ticker(self, symbol: str):
        try:
            from yahooquery import Ticker
        except ImportError as exc:
            raise YahooQueryError("yahooquery is not installed. Run: py -m pip install -e .") from exc
        return Ticker(symbol)

    def historical_prices(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        asset = self.ticker(ticker)
        history = asset.history(start=start_date, end=end_date, adj_ohlc=self.adj_ohlc)
        if history is None or history.empty:
            return pd.DataFrame(columns=["date", "ticker", "close"])

        history = history.reset_index()
        close_col = "adjclose" if "adjclose" in history.columns else "close"
        out = history[["date", close_col]].rename(columns={close_col: "close"}).copy()
        out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.date
        out["ticker"] = ticker
        return out[["date", "ticker", "close"]]

    def profile(self, ticker: str) -> dict[str, Any]:
        profile = self.ticker(ticker).asset_profile
        if isinstance(profile, dict):
            item = profile.get(ticker, {})
            return item if isinstance(item, dict) else {}
        return {}

    def statements(self, ticker: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        asset = self.ticker(ticker)
        income = asset.income_statement(frequency="a")
        balance = asset.balance_sheet(frequency="a")
        return _clean_statement(income), _clean_statement(balance)

    def dividends(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        dividends = self.ticker(ticker).dividend_history(start=start_date, end=end_date)
        if dividends is None or dividends.empty:
            return pd.DataFrame(columns=["date", "dividend"])

        out = dividends.reset_index()
        value_col = "dividends" if "dividends" in out.columns else out.columns[-1]
        out = out.rename(columns={value_col: "dividend"})
        out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None)
        return out[["date", "dividend"]]


def _clean_statement(statement: pd.DataFrame) -> pd.DataFrame:
    if statement is None or statement.empty:
        return pd.DataFrame()
    out = statement.reset_index()
    if "asOfDate" not in out.columns:
        return pd.DataFrame()
    out = out.rename(columns={"asOfDate": "date"})
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None)
    return out

