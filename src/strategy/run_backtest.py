from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .backtest import calculate_metrics
from .backtest import Backtester
from .config import StrategyConfig
from .data import load_csv_data
from .sentiment import load_sentiment_signals


def run_and_save(
    *,
    prices_path: Path,
    fundamentals_path: Path,
    output_dir: Path,
    stock_count: int,
    benchmark: str,
    sentiment_signals_path: Path | None = None,
    sentiment_weight: float | None = None,
    sentiment_lookback_days: int | None = None,
    min_value_pass_count: int | None = None,
    min_current_ratio: float | None = None,
    use_debt_asset_filter: bool | None = None,
    require_positive_roe: bool | None = None,
) -> None:
    data = load_csv_data(prices_path, fundamentals_path)
    config_kwargs = {"stock_count": stock_count, "benchmark_ticker": benchmark}
    if sentiment_weight is not None:
        config_kwargs["sentiment_weight"] = sentiment_weight
    if sentiment_lookback_days is not None:
        config_kwargs["sentiment_lookback_days"] = sentiment_lookback_days
    if min_value_pass_count is not None:
        config_kwargs["min_value_pass_count"] = min_value_pass_count
    if min_current_ratio is not None:
        config_kwargs["min_current_ratio"] = min_current_ratio
    if use_debt_asset_filter is not None:
        config_kwargs["use_debt_asset_filter"] = use_debt_asset_filter
    if require_positive_roe is not None:
        config_kwargs["require_positive_roe"] = require_positive_roe
    config = StrategyConfig(**config_kwargs)
    sentiment = load_sentiment_signals(sentiment_signals_path)
    result = Backtester(data.prices, data.fundamentals, config, sentiment=sentiment).run()

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(result.equity_curve, output_dir / "equity_curve.csv")
    _write_csv(result.trades, output_dir / "trades.csv")
    _write_csv(result.rebalances, output_dir / "rebalances.csv")
    _write_csv(result.selection_snapshots, output_dir / "selection_snapshots.csv")
    _write_csv(result.selection_diagnostics, output_dir / "selection_diagnostics.csv")

    benchmark_curve = build_benchmark_curve(data.prices, benchmark, config.initial_cash)
    benchmark_metrics = calculate_metrics(benchmark_curve) if not benchmark_curve.empty else {}
    _write_csv(benchmark_curve, output_dir / "benchmark_curve.csv")

    summary = build_summary(result.metrics, benchmark_metrics, benchmark)
    summary_row = {
        **{f"strategy_{key}": value for key, value in result.metrics.items()},
        **{f"benchmark_{key}": value for key, value in benchmark_metrics.items()},
        **summary,
        "trades": len(result.trades),
        "rebalances": len(result.rebalances),
        "selection_rows": len(result.selection_snapshots),
        "sentiment_signals": len(sentiment),
        "sentiment_weight": config.sentiment_weight,
        "sentiment_lookback_days": config.sentiment_lookback_days,
        "min_value_pass_count": config.min_value_pass_count,
        "min_current_ratio": config.min_current_ratio,
        "use_debt_asset_filter": config.use_debt_asset_filter,
        "require_positive_roe": config.require_positive_roe,
    }
    pd.DataFrame([summary_row]).to_csv(output_dir / "summary.csv", index=False)
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump({"strategy": result.metrics, "benchmark": benchmark_metrics, "summary": summary}, handle, indent=2)

    print(f"wrote results to {output_dir}")
    for key, value in result.metrics.items():
        print(f"{key}: {value:.4f}")
    if benchmark_metrics:
        print(f"{benchmark}_total_return: {benchmark_metrics.get('total_return', 0.0):.4f}")
        print(f"excess_total_return: {summary.get('excess_total_return', 0.0):.4f}")


def _write_csv(df, path: Path) -> None:
    if df is None or df.empty:
        path.write_text("", encoding="utf-8")
        return
    df.to_csv(path, index=False)


def build_benchmark_curve(prices: pd.DataFrame, benchmark: str, initial_cash: float) -> pd.DataFrame:
    benchmark_prices = prices[prices["ticker"] == benchmark].copy()
    if benchmark_prices.empty:
        return pd.DataFrame()

    benchmark_prices = benchmark_prices.sort_values("date")
    first_close = benchmark_prices["close"].iloc[0]
    if first_close <= 0:
        return pd.DataFrame()

    shares = initial_cash / first_close
    out = benchmark_prices[["date", "close"]].copy()
    out["equity"] = out["close"] * shares
    out["cash"] = 0.0
    out["positions"] = 1
    return out[["date", "equity", "cash", "positions"]]


def build_summary(strategy_metrics: dict[str, float], benchmark_metrics: dict[str, float], benchmark: str) -> dict:
    summary = {"benchmark": benchmark, "benchmark_available": bool(benchmark_metrics)}
    if not benchmark_metrics:
        return summary

    summary["excess_total_return"] = strategy_metrics.get("total_return", 0.0) - benchmark_metrics.get("total_return", 0.0)
    summary["excess_cagr"] = strategy_metrics.get("cagr", 0.0) - benchmark_metrics.get("cagr", 0.0)
    summary["sharpe_difference"] = strategy_metrics.get("sharpe", 0.0) - benchmark_metrics.get("sharpe", 0.0)
    summary["max_drawdown_difference"] = strategy_metrics.get("max_drawdown", 0.0) - benchmark_metrics.get("max_drawdown", 0.0)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the strategy backtest and save research artifacts.")
    parser.add_argument("--prices", required=True, help="Path to prices CSV.")
    parser.add_argument("--fundamentals", required=True, help="Path to fundamentals CSV.")
    parser.add_argument("--output-dir", default="data/results/latest", help="Directory for result artifacts.")
    parser.add_argument("--stock-count", type=int, default=10, help="Number of holdings.")
    parser.add_argument("--benchmark", default="SPY", help="Benchmark ticker used for market stop-loss.")
    parser.add_argument("--sentiment-signals", default=None, help="Optional sentiment_signals.csv path.")
    parser.add_argument("--sentiment-weight", type=float, default=None, help="Override sentiment score blend weight.")
    parser.add_argument("--sentiment-lookback-days", type=int, default=None, help="Override sentiment lookback window.")
    parser.add_argument("--min-value-pass-count", type=int, default=None, help="Minimum P/B, P/E, dividend-yield filters passed.")
    parser.add_argument("--min-current-ratio", type=float, default=None, help="Minimum current ratio filter.")
    parser.add_argument("--disable-debt-filter", action="store_true", help="Disable debt/assets below median filter.")
    parser.add_argument("--disable-roe-filter", action="store_true", help="Disable positive 3-year ROE filter.")
    args = parser.parse_args()

    run_and_save(
        prices_path=Path(args.prices),
        fundamentals_path=Path(args.fundamentals),
        output_dir=Path(args.output_dir),
        stock_count=args.stock_count,
        benchmark=args.benchmark,
        sentiment_signals_path=Path(args.sentiment_signals) if args.sentiment_signals else None,
        sentiment_weight=args.sentiment_weight,
        sentiment_lookback_days=args.sentiment_lookback_days,
        min_value_pass_count=args.min_value_pass_count,
        min_current_ratio=args.min_current_ratio,
        use_debt_asset_filter=False if args.disable_debt_filter else None,
        require_positive_roe=False if args.disable_roe_filter else None,
    )


if __name__ == "__main__":
    main()
