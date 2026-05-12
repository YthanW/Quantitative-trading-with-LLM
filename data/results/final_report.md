# Final Backtest Report

## Project Scope

This run validates the full research pipeline for a U.S. equity value-quality strategy augmented with FinBERT sentiment from earnings-call transcripts.

- Price and fundamental data: `yahooquery`
- Text source: STRUX earnings-call transcripts
- Sentiment model: pretrained FinBERT
- Portfolio construction: equal-weighted long-only portfolio
- Rebalance frequency: quarterly
- Risk controls: stock-level stop loss and benchmark drawdown stop
- Benchmark: SPY

## Final Run Configuration

The complete verification run used the compact research universe generated from 200 FinBERT-scored transcript events. The financial filters were relaxed for this validation run so the candidate pool was large enough for sentiment-adjusted ranking to change portfolio holdings.

- Holdings: 10
- Value filters required: 2 of 3
- Current-ratio threshold: 0.0
- Debt/assets filter: disabled
- 3-year positive ROE filter: disabled
- FinBERT sentiment weight: 0.6
- Sentiment lookback: 1500 days

## Results

| Run | Total return | CAGR | Annual volatility | Sharpe | Max drawdown | Trades | Rebalances |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Factor only | -19.73% | -5.36% | 8.41% | -0.615 | -29.13% | 61 | 6 |
| FinBERT adjusted | -23.82% | -6.59% | 8.33% | -0.780 | -28.77% | 62 | 6 |
| SPY benchmark | 52.04% | 11.07% | 18.02% | 0.675 | -24.50% | n/a | n/a |

## Interpretation

The final validation confirms that the end-to-end system works: transcript events are converted into FinBERT sentiment signals, signals are merged into quarterly stock selection, and sentiment-adjusted ranking changes portfolio holdings in later rebalances.

In this compact validation sample, FinBERT did not improve realized return versus the factor-only baseline. That is still a usable research outcome: the project demonstrates a complete agentic data and backtesting pipeline, validates signal integration, and produces comparable strategy diagnostics for further parameter or sample-size research.

## Resume-Friendly Summary

Built an end-to-end U.S. equity research pipeline combining multi-factor fundamental screening with FinBERT-based earnings-call sentiment. Integrated yahooquery price/fundamental data, STRUX transcript events, sentiment scoring, equal-weighted quarterly portfolio construction, stop-loss controls, and benchmark comparison. Ran a full validation backtest versus SPY and produced factor-only vs sentiment-adjusted diagnostics showing that NLP signals actively changed portfolio composition.

## Verification

Final test command:

```powershell
py -B -m pytest -p no:cacheprovider
```

Result: 4 passed.
