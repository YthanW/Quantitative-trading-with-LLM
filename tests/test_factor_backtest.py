from pathlib import Path

import pandas as pd

from src.strategy.backtest import Backtester
from src.strategy.config import StrategyConfig
from src.strategy.data import load_csv_data
from src.strategy.factors import select_candidates


def _write_market_data(tmp_path: Path) -> tuple[Path, Path]:
    dates = pd.bdate_range("2023-01-03", "2023-04-05")
    tickers = ["AAA", "BBB", "CCC", "DDD", "SPY"]
    prices = pd.DataFrame(
        {"date": dt, "ticker": ticker, "close": 100.0 + i}
        for i, dt in enumerate(dates)
        for ticker in tickers
    )
    fundamentals = pd.DataFrame(
        [
            {
                "date": "2022-12-31",
                "ticker": "AAA",
                "industry": "Technology",
                "pb_ratio": 1.0,
                "pe_ratio": 8.0,
                "dividend_yield": 0.04,
                "current_assets": 200.0,
                "current_liabilities": 100.0,
                "total_assets": 1000.0,
                "total_liabilities": 100.0,
                "roe_t1": 0.1,
                "roe_t2": 0.1,
                "roe_t3": 0.1,
            },
            {
                "date": "2022-12-31",
                "ticker": "BBB",
                "industry": "Technology",
                "pb_ratio": 2.0,
                "pe_ratio": 20.0,
                "dividend_yield": 0.02,
                "current_assets": 150.0,
                "current_liabilities": 100.0,
                "total_assets": 1000.0,
                "total_liabilities": 500.0,
                "roe_t1": 0.1,
                "roe_t2": 0.1,
                "roe_t3": 0.1,
            },
            {
                "date": "2022-12-31",
                "ticker": "CCC",
                "industry": "Technology",
                "pb_ratio": 3.0,
                "pe_ratio": 30.0,
                "dividend_yield": 0.01,
                "current_assets": 150.0,
                "current_liabilities": 100.0,
                "total_assets": 1000.0,
                "total_liabilities": 600.0,
                "roe_t1": 0.1,
                "roe_t2": 0.1,
                "roe_t3": 0.1,
            },
            {
                "date": "2022-12-31",
                "ticker": "DDD",
                "industry": "Technology",
                "pb_ratio": 4.0,
                "pe_ratio": 40.0,
                "dividend_yield": 0.005,
                "current_assets": 150.0,
                "current_liabilities": 100.0,
                "total_assets": 1000.0,
                "total_liabilities": 700.0,
                "roe_t1": 0.1,
                "roe_t2": 0.1,
                "roe_t3": 0.1,
            },
        ]
    )
    prices_path = tmp_path / "prices.csv"
    fundamentals_path = tmp_path / "fundamentals.csv"
    prices.to_csv(prices_path, index=False)
    fundamentals.to_csv(fundamentals_path, index=False)
    return prices_path, fundamentals_path


def test_select_candidates_returns_ranked_tickers(tmp_path: Path):
    prices_path, fundamentals_path = _write_market_data(tmp_path)
    data = load_csv_data(prices_path, fundamentals_path)

    selected = select_candidates(data.fundamentals, "2023-01-03", StrategyConfig(stock_count=3))

    assert list(selected["ticker"]) == ["AAA"]
    assert selected["value_quality_score"].is_monotonic_increasing


def test_backtester_runs_minimal_data(tmp_path: Path):
    prices_path, fundamentals_path = _write_market_data(tmp_path)
    data = load_csv_data(prices_path, fundamentals_path)

    result = Backtester(data.prices, data.fundamentals, StrategyConfig(stock_count=3)).run()

    assert not result.equity_curve.empty
    assert len(result.trades) > 0
    assert "sharpe" in result.metrics
