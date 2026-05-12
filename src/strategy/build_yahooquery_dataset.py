from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .providers.yahooquery_provider import YahooQueryClient


def build_dataset(
    *,
    output_dir: Path,
    start_date: str,
    end_date: str,
    tickers: list[str],
    max_tickers: int | None = None,
    cache_dir: Path | None = None,
    refresh: bool = False,
    fundamental_lag_days: int = 90,
    benchmark: str | None = "SPY",
) -> None:
    tickers = sorted(set(t.strip().upper() for t in tickers if t.strip()))
    if max_tickers:
        tickers = tickers[:max_tickers]
    if not tickers:
        raise ValueError("Provide at least one ticker through --tickers or --universe-csv.")

    client = YahooQueryClient()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = cache_dir or Path("data/cache/yahooquery")
    price_cache_dir = cache_dir / "prices"
    fundamental_cache_dir = cache_dir / "fundamentals"
    price_cache_dir.mkdir(parents=True, exist_ok=True)
    fundamental_cache_dir.mkdir(parents=True, exist_ok=True)

    prices = []
    fundamentals = []
    failures = []
    for i, ticker in enumerate(tickers, start=1):
        source = "download" if refresh or not (price_cache_dir / f"{ticker}.csv").exists() else "cache"
        print(f"[{i}/{len(tickers)}] {source} {ticker}")
        try:
            price_df = load_or_build_ticker_prices(
                client=client,
                ticker=ticker,
                start_date=start_date,
                end_date=end_date,
                cache_path=price_cache_dir / f"{ticker}.csv",
                refresh=refresh,
            )
            if price_df.empty:
                failures.append({"ticker": ticker, "reason": "no prices"})
                print(f"  skipped {ticker}: no prices")
                continue
            prices.append(price_df)

            fundamental_df = load_or_build_ticker_fundamentals(
                client=client,
                ticker=ticker,
                prices=price_df,
                start_date=start_date,
                end_date=end_date,
                cache_path=fundamental_cache_dir / f"{ticker}.csv",
                refresh=refresh,
                fundamental_lag_days=fundamental_lag_days,
            )
            if fundamental_df.empty:
                failures.append({"ticker": ticker, "reason": "no usable fundamentals"})
                print(f"  skipped {ticker}: no usable fundamentals")
                continue
            fundamentals.append(fundamental_df)
        except Exception as exc:
            failures.append({"ticker": ticker, "reason": str(exc)})
            print(f"  failed {ticker}: {exc}")

    if benchmark and benchmark.upper() not in tickers:
        benchmark = benchmark.upper()
        print(f"[benchmark] cache/download {benchmark}")
        benchmark_prices = load_or_build_ticker_prices(
            client=client,
            ticker=benchmark,
            start_date=start_date,
            end_date=end_date,
            cache_path=price_cache_dir / f"{benchmark}.csv",
            refresh=refresh,
        )
        if not benchmark_prices.empty:
            prices.append(benchmark_prices)
        else:
            failures.append({"ticker": benchmark, "reason": "no benchmark prices"})

    if not prices:
        raise RuntimeError("No price data downloaded.")
    if not fundamentals:
        raise RuntimeError("No fundamental data generated.")

    price_out = pd.concat(prices, ignore_index=True)
    price_out["date"] = pd.to_datetime(price_out["date"]).dt.date.astype(str)
    price_out = price_out.sort_values(["date", "ticker"])

    fundamental_out = pd.concat(fundamentals, ignore_index=True)
    fundamental_out["date"] = pd.to_datetime(fundamental_out["date"]).dt.date.astype(str)
    if "fiscal_period_end" in fundamental_out.columns:
        fundamental_out["fiscal_period_end"] = pd.to_datetime(fundamental_out["fiscal_period_end"]).dt.date.astype(str)
    fundamental_out = fundamental_out.sort_values(["date", "ticker"])
    universe = pd.DataFrame({"symbol": tickers})

    price_out.to_csv(output_dir / "prices.csv", index=False)
    fundamental_out.to_csv(output_dir / "fundamentals.csv", index=False)
    universe.to_csv(output_dir / "universe.csv", index=False)
    if failures:
        pd.DataFrame(failures).to_csv(output_dir / "failures.csv", index=False)

    print(f"wrote {output_dir / 'prices.csv'}")
    print(f"wrote {output_dir / 'fundamentals.csv'}")
    print(f"wrote {output_dir / 'universe.csv'}")
    if failures:
        print(f"wrote {output_dir / 'failures.csv'}")


def load_or_build_ticker_prices(
    *,
    client: YahooQueryClient,
    ticker: str,
    start_date: str,
    end_date: str,
    cache_path: Path,
    refresh: bool,
) -> pd.DataFrame:
    if cache_path.exists() and not refresh:
        return pd.read_csv(cache_path, parse_dates=["date"])

    price_df = client.historical_prices(ticker, start_date, end_date)
    price_df.to_csv(cache_path, index=False)
    return price_df


def load_or_build_ticker_fundamentals(
    *,
    client: YahooQueryClient,
    ticker: str,
    prices: pd.DataFrame,
    start_date: str,
    end_date: str,
    cache_path: Path,
    refresh: bool,
    fundamental_lag_days: int,
) -> pd.DataFrame:
    if cache_path.exists() and not refresh:
        cached = pd.read_csv(cache_path, parse_dates=["date"])
        if "fundamental_lag_days" in cached.columns and (cached["fundamental_lag_days"] == fundamental_lag_days).all():
            return cached

    fundamental_df = build_fundamental_rows(client, ticker, prices, start_date, end_date, fundamental_lag_days)
    fundamental_df.to_csv(cache_path, index=False)
    return fundamental_df


def build_fundamental_rows(
    client: YahooQueryClient,
    ticker: str,
    prices: pd.DataFrame,
    start_date: str,
    end_date: str,
    fundamental_lag_days: int,
) -> pd.DataFrame:
    profile = client.profile(ticker)
    industry = profile.get("industry") or profile.get("sector") or "UNKNOWN"
    income, balance = client.statements(ticker)
    dividends = client.dividends(ticker, start_date, end_date)
    if income.empty or balance.empty:
        return pd.DataFrame()

    income = _annual_statement(income, required_columns=["NetIncome", "NetIncomeCommonStockholders"])
    balance = _annual_statement(
        balance,
        required_columns=[
            "StockholdersEquity",
            "TotalEquityGrossMinorityInterest",
            "CurrentAssets",
            "CurrentLiabilities",
            "TotalAssets",
            "TotalLiabilitiesNetMinorityInterest",
        ],
    )
    if income.empty or balance.empty:
        return pd.DataFrame()

    rows = []
    balance = balance.sort_values("date")
    income = income.sort_values("date")
    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"])

    for _, balance_row in balance.iterrows():
        fiscal_period_end = balance_row["date"]
        available_date = fiscal_period_end + pd.Timedelta(days=fundamental_lag_days)
        income_row = _latest_on_or_before(income, fiscal_period_end)
        if income_row is None:
            continue

        price = _latest_price_on_or_before(prices, available_date)
        if price is None or price <= 0:
            continue

        shares = _first_present(balance_row, ["OrdinarySharesNumber", "ShareIssued"])
        equity = _first_present(balance_row, ["StockholdersEquity", "TotalEquityGrossMinorityInterest", "CommonStockEquity"])
        net_income = _first_present(income_row, ["NetIncome", "NetIncomeCommonStockholders"])
        current_assets = _first_present(balance_row, ["CurrentAssets"])
        current_liabilities = _first_present(balance_row, ["CurrentLiabilities"])
        total_assets = _first_present(balance_row, ["TotalAssets"])
        total_liabilities = _first_present(balance_row, ["TotalLiabilitiesNetMinorityInterest"])

        required = [shares, equity, net_income, current_assets, current_liabilities, total_assets, total_liabilities]
        if any(pd.isna(v) for v in required):
            continue
        if shares <= 0 or equity <= 0 or net_income <= 0:
            continue

        roe_values = _trailing_roe_values(income, balance, fiscal_period_end, years=3)
        if len(roe_values) < 3:
            continue

        book_value_per_share = equity / shares
        eps = net_income / shares
        trailing_dividend = _trailing_dividend_per_share(dividends, available_date)

        rows.append(
            {
                "fiscal_period_end": fiscal_period_end.date().isoformat(),
                "date": available_date.date().isoformat(),
                "ticker": ticker,
                "industry": industry,
                "pb_ratio": price / book_value_per_share if book_value_per_share > 0 else float("nan"),
                "pe_ratio": price / eps if eps > 0 else float("nan"),
                "dividend_yield": trailing_dividend / price if price > 0 else 0.0,
                "current_assets": current_assets,
                "current_liabilities": current_liabilities,
                "total_assets": total_assets,
                "total_liabilities": total_liabilities,
                "roe_t1": roe_values[0],
                "roe_t2": roe_values[1],
                "roe_t3": roe_values[2],
                "fundamental_lag_days": fundamental_lag_days,
            }
        )

    return pd.DataFrame(rows)


def _latest_on_or_before(df: pd.DataFrame, dt: pd.Timestamp) -> pd.Series | None:
    eligible = df[df["date"] <= dt].sort_values("date")
    if eligible.empty:
        return None
    return eligible.iloc[-1]


def _annual_statement(df: pd.DataFrame, required_columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    if "periodType" in out.columns:
        out = out[out["periodType"] == "12M"].copy()

    existing_required = [col for col in required_columns if col in out.columns]
    if existing_required:
        out["_nonnull_count"] = out[existing_required].notna().sum(axis=1)
        out = out.sort_values(["date", "_nonnull_count"], ascending=[True, False])
        out = out.drop_duplicates(subset=["date"], keep="last").drop(columns=["_nonnull_count"])
    else:
        out = out.drop_duplicates(subset=["date"], keep="last")
    return out.sort_values("date")


def _latest_price_on_or_before(prices: pd.DataFrame, dt: pd.Timestamp) -> float | None:
    eligible = prices[prices["date"] <= dt].sort_values("date")
    if eligible.empty:
        return None
    return float(eligible.iloc[-1]["close"])


def _trailing_roe_values(income: pd.DataFrame, balance: pd.DataFrame, dt: pd.Timestamp, years: int) -> list[float]:
    values = []
    eligible_balance = balance[balance["date"] <= dt].sort_values("date", ascending=False)
    for _, balance_row in eligible_balance.iterrows():
        income_row = _latest_on_or_before(income, balance_row["date"])
        if income_row is None:
            continue
        net_income = _first_present(income_row, ["NetIncome", "NetIncomeCommonStockholders"])
        equity = _first_present(balance_row, ["StockholdersEquity", "TotalEquityGrossMinorityInterest", "CommonStockEquity"])
        if pd.notna(net_income) and pd.notna(equity) and equity > 0:
            values.append(float(net_income) / float(equity))
        if len(values) == years:
            break
    return values


def _trailing_dividend_per_share(dividends: pd.DataFrame, dt: pd.Timestamp) -> float:
    if dividends.empty:
        return 0.0
    start = dt - pd.DateOffset(years=1)
    window = dividends[(dividends["date"] > start) & (dividends["date"] <= dt)]
    return float(window["dividend"].sum()) if not window.empty else 0.0


def _first_present(row: pd.Series, columns: list[str]) -> float:
    for col in columns:
        if col in row and pd.notna(row[col]):
            return float(row[col])
    return float("nan")


def _read_tickers(args: argparse.Namespace) -> list[str]:
    tickers = []
    if args.tickers:
        tickers.extend(args.tickers.split(","))
    if args.universe_csv:
        df = pd.read_csv(args.universe_csv)
        ticker_column = args.ticker_column
        if ticker_column not in df.columns and ticker_column == "symbol" and "yahoo_symbol" in df.columns:
            ticker_column = "yahoo_symbol"
        if ticker_column not in df.columns:
            raise ValueError(f"{args.universe_csv} is missing ticker column: {ticker_column}")
        tickers.extend(df[ticker_column].dropna().astype(str).tolist())
    return tickers


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local CSV datasets from yahooquery.")
    parser.add_argument("--output-dir", default="data/processed/yahooquery", help="Directory for generated CSV files.")
    parser.add_argument("--start-date", default="2022-01-01", help="Historical price start date.")
    parser.add_argument("--end-date", default="2025-12-31", help="Historical price end date.")
    parser.add_argument("--tickers", default=None, help="Comma-separated tickers.")
    parser.add_argument("--universe-csv", default=None, help="Optional CSV containing a ticker column.")
    parser.add_argument("--ticker-column", default="yahoo_symbol", help="Ticker column for --universe-csv.")
    parser.add_argument("--max-tickers", type=int, default=None, help="Limit ticker count for testing.")
    parser.add_argument("--cache-dir", default="data/cache/yahooquery", help="Per-ticker cache directory.")
    parser.add_argument("--refresh", action="store_true", help="Ignore cached ticker files and re-download.")
    parser.add_argument(
        "--fundamental-lag-days",
        type=int,
        default=90,
        help="Days after fiscal period end before fundamentals become available to the strategy.",
    )
    parser.add_argument("--benchmark", default="SPY", help="Benchmark price ticker to include without fundamentals.")
    args = parser.parse_args()

    build_dataset(
        output_dir=Path(args.output_dir),
        start_date=args.start_date,
        end_date=args.end_date,
        tickers=_read_tickers(args),
        max_tickers=args.max_tickers,
        cache_dir=Path(args.cache_dir),
        refresh=args.refresh,
        fundamental_lag_days=args.fundamental_lag_days,
        benchmark=args.benchmark,
    )


if __name__ == "__main__":
    main()
