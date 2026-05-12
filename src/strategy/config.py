from dataclasses import dataclass


@dataclass(frozen=True)
class StrategyConfig:
    stock_count: int = 10
    rebalance_months: tuple[int, ...] = (1, 4, 7, 10)
    pb_quantile: float = 0.30
    pe_quantile: float = 0.40
    dividend_yield_quantile: float = 0.60
    min_value_pass_count: int = 3
    min_current_ratio: float = 1.20
    use_debt_asset_filter: bool = True
    require_positive_roe: bool = True
    stop_loss_pct: float = 0.15
    benchmark_ticker: str = "SPY"
    market_stop_lookback_days: int = 10
    market_stop_drawdown: float = 0.10
    initial_cash: float = 100_000.0
    transaction_cost_bps: float = 5.0
    sentiment_lookback_days: int = 90
    sentiment_weight: float = 0.20
