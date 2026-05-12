# FinBERT-Augmented U.S. Equity Strategy

This project implements a compact research pipeline for a U.S. equity strategy:

1. Build earnings-call text events from STRUX transcripts.
2. Score the transcript text with a pretrained FinBERT model.
3. Build point-in-time price and fundamental data with `yahooquery`.
4. Run a value-quality quarterly rebalance backtest.
5. Compare a factor-only portfolio with a FinBERT-adjusted portfolio.

The current lightweight final run uses a small STRUX-derived universe and 200 FinBERT-scored transcript events so the full loop can produce results quickly.

## Setup

```powershell
py -m pip install -e .[dev]
```

No OpenAI key is required. Hugging Face may ask for login/token if the selected transcript dataset or FinBERT model requires it in your environment.

## Pipeline

Build text events:

```powershell
py -m src.strategy.build_strux_events --output data/text_events/strux_2022_2024_500.csv --split full --max-events 500 --start-date 2022-01-01 --end-date 2024-12-31 --max-text-chars 12000
```

Score the first 200 events with FinBERT:

```powershell
py -m src.strategy.finbert_sentiment_extractor --input data/text_events/strux_2022_2024_500.csv --output data/sentiment/finbert_strux_2022_2024_200_signals.csv --max-events 200 --chunk-chars 2500
```

Build the universe from scored signals:

```powershell
py -m src.strategy.build_universe_from_signals --input data/sentiment/finbert_strux_2022_2024_200_signals.csv --output data/universe/strux200_tickers.csv
```

Build the yahooquery dataset:

```powershell
py -m src.strategy.build_yahooquery_dataset --output-dir data/processed/pit_strux200_tickers --start-date 2022-01-01 --end-date 2025-12-31 --universe-csv data/universe/strux200_tickers.csv --ticker-column symbol --cache-dir data/cache/yahooquery --fundamental-lag-days 90 --benchmark SPY
```

Run the factor-only baseline:

```powershell
py -m src.strategy.run_backtest --prices data/processed/pit_strux200_tickers/prices.csv --fundamentals data/processed/pit_strux200_tickers/fundamentals.csv --output-dir data/results/final_factor_relaxed --stock-count 10 --benchmark SPY --min-value-pass-count 2 --min-current-ratio 0 --disable-debt-filter --disable-roe-filter
```

Run the FinBERT-adjusted strategy:

```powershell
py -m src.strategy.run_backtest --prices data/processed/pit_strux200_tickers/prices.csv --fundamentals data/processed/pit_strux200_tickers/fundamentals.csv --sentiment-signals data/sentiment/finbert_strux_2022_2024_200_signals.csv --output-dir data/results/final_finbert_relaxed --stock-count 10 --benchmark SPY --sentiment-weight 0.6 --sentiment-lookback-days 1500 --min-value-pass-count 2 --min-current-ratio 0 --disable-debt-filter --disable-roe-filter
```

Compare the two runs:

```powershell
py -m src.strategy.compare_results --baseline data/results/final_factor_relaxed --experiment data/results/final_finbert_relaxed --output data/results/final_finbert_comparison.json
```

## Current Lightweight Result

Using cached yahooquery data and 200 FinBERT transcript signals:

| Run | Total return | CAGR | Sharpe | Max drawdown |
| --- | ---: | ---: | ---: | ---: |
| Factor only | -19.73% | -5.36% | -0.615 | -29.13% |
| FinBERT adjusted | -23.82% | -6.59% | -0.780 | -28.77% |
| SPY benchmark | 52.04% | 11.07% | 0.675 | -24.50% |

The FinBERT signal changes holdings in later 2025 rebalances, so the sentiment layer is active. In this small quick-run experiment it worsens return, which is useful research feedback rather than a production conclusion.

## Tests

```powershell
py -m pytest
```
