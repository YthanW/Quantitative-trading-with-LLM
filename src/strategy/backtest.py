from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .config import StrategyConfig
from .factors import select_candidates_with_diagnostics


@dataclass
class Position:
    shares: float
    entry_price: float


@dataclass
class BacktestResult:
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    rebalances: pd.DataFrame
    selection_snapshots: pd.DataFrame
    selection_diagnostics: pd.DataFrame
    metrics: dict[str, float] = field(default_factory=dict)


class Backtester:
    def __init__(
        self,
        prices: pd.DataFrame,
        fundamentals: pd.DataFrame,
        config: StrategyConfig,
        sentiment: pd.DataFrame | None = None,
    ):
        self.prices = prices.copy()
        self.fundamentals = fundamentals.copy()
        self.config = config
        self.sentiment = sentiment.copy() if sentiment is not None else pd.DataFrame()
        self.cash = config.initial_cash
        self.positions: dict[str, Position] = {}
        self.trades: list[dict] = []
        self.rebalances: list[dict] = []
        self.selection_snapshots: list[pd.DataFrame] = []
        self.selection_diagnostics: list[dict] = []

    def run(self) -> BacktestResult:
        price_matrix = self._price_matrix()
        dates = list(price_matrix.index)
        equity_rows = []
        last_rebalance_month: tuple[int, int] | None = None

        for dt in dates:
            prices_today = price_matrix.loc[dt].dropna()
            if prices_today.empty:
                continue

            if self._market_stop_triggered(dt, price_matrix):
                self._liquidate_all(dt, prices_today, reason="market_stop")
                equity_rows.append(
                    {
                        "date": dt,
                        "equity": self._portfolio_value(prices_today),
                        "cash": self.cash,
                        "positions": len(self.positions),
                    }
                )
                continue

            self._apply_stock_stop_losses(dt, prices_today)

            if self._is_rebalance_date(dt, last_rebalance_month):
                selection = select_candidates_with_diagnostics(self.fundamentals, dt, self.config, sentiment=self.sentiment)
                targets = selection.selected["ticker"].tolist()
                if not selection.snapshot.empty:
                    self.selection_snapshots.append(selection.snapshot)
                self.selection_diagnostics.append(selection.diagnostics)
                self._rebalance(dt, targets, prices_today)
                last_rebalance_month = (dt.year, dt.month)

            equity_rows.append(
                {
                    "date": dt,
                    "equity": self._portfolio_value(prices_today),
                    "cash": self.cash,
                    "positions": len(self.positions),
                }
            )

        equity_curve = pd.DataFrame(equity_rows)
        trades = pd.DataFrame(self.trades)
        rebalances = pd.DataFrame(self.rebalances)
        snapshots = pd.concat(self.selection_snapshots, ignore_index=True) if self.selection_snapshots else pd.DataFrame()
        diagnostics = pd.DataFrame(self.selection_diagnostics)
        return BacktestResult(
            equity_curve=equity_curve,
            trades=trades,
            rebalances=rebalances,
            selection_snapshots=snapshots,
            selection_diagnostics=diagnostics,
            metrics=calculate_metrics(equity_curve),
        )

    def _price_matrix(self) -> pd.DataFrame:
        return self.prices.pivot(index="date", columns="ticker", values="close").sort_index()

    def _is_rebalance_date(self, dt: pd.Timestamp, last_rebalance_month: tuple[int, int] | None) -> bool:
        month_key = (dt.year, dt.month)
        return dt.month in self.config.rebalance_months and month_key != last_rebalance_month

    def _rebalance(self, dt: pd.Timestamp, targets: list[str], prices_today: pd.Series) -> None:
        for ticker in list(self.positions):
            if ticker not in targets:
                self._sell_all(dt, ticker, prices_today, reason="rebalance_sell")

        if not targets:
            return

        portfolio_value = self._portfolio_value(prices_today)
        target_value = portfolio_value / len(targets)
        for ticker in targets:
            if ticker in prices_today:
                self._order_target_value(dt, ticker, target_value, prices_today[ticker], reason="rebalance_target")

        self.rebalances.append({"date": dt, "targets": ",".join(targets), "reason": "quarterly_rebalance"})

    def _apply_stock_stop_losses(self, dt: pd.Timestamp, prices_today: pd.Series) -> None:
        for ticker, pos in list(self.positions.items()):
            if ticker not in prices_today:
                continue
            if prices_today[ticker] <= pos.entry_price * (1.0 - self.config.stop_loss_pct):
                self._sell_all(dt, ticker, prices_today, reason="stock_stop_loss")

    def _market_stop_triggered(self, dt: pd.Timestamp, price_matrix: pd.DataFrame) -> bool:
        ticker = self.config.benchmark_ticker
        if ticker not in price_matrix.columns:
            return False

        history = price_matrix.loc[:dt, ticker].dropna().tail(self.config.market_stop_lookback_days)
        if len(history) < self.config.market_stop_lookback_days:
            return False

        drawdown = 1.0 - float(history.iloc[-1] / history.iloc[0])
        return drawdown >= self.config.market_stop_drawdown

    def _liquidate_all(self, dt: pd.Timestamp, prices_today: pd.Series, reason: str) -> None:
        tickers = list(self.positions)
        for ticker in tickers:
            self._sell_all(dt, ticker, prices_today, reason=reason)
        if tickers:
            self.rebalances.append({"date": dt, "targets": "", "reason": reason})

    def _sell_all(self, dt: pd.Timestamp, ticker: str, prices_today: pd.Series, reason: str) -> None:
        if ticker not in self.positions or ticker not in prices_today:
            return
        self._order_target_value(dt, ticker, 0.0, prices_today[ticker], reason=reason)

    def _order_target_value(self, dt: pd.Timestamp, ticker: str, target_value: float, price: float, reason: str) -> None:
        if price <= 0:
            return

        current = self.positions.get(ticker)
        current_shares = current.shares if current else 0.0
        current_value = current_shares * price
        diff_value = target_value - current_value
        if abs(diff_value) < 1.0:
            return

        cost = abs(diff_value) * self.config.transaction_cost_bps / 10_000.0
        shares_delta = diff_value / price
        self.cash -= diff_value + cost

        new_shares = current_shares + shares_delta
        if new_shares <= 1e-9:
            self.positions.pop(ticker, None)
        else:
            entry_price = current.entry_price if current else price
            self.positions[ticker] = Position(shares=new_shares, entry_price=entry_price)

        self.trades.append(
            {
                "date": dt,
                "ticker": ticker,
                "side": "buy" if shares_delta > 0 else "sell",
                "reason": reason,
                "shares_delta": shares_delta,
                "price": price,
                "trade_value": diff_value,
                "cost": cost,
            }
        )

    def _portfolio_value(self, prices_today: pd.Series) -> float:
        value = self.cash
        for ticker, pos in self.positions.items():
            if ticker in prices_today:
                value += pos.shares * prices_today[ticker]
        return value


def calculate_metrics(equity_curve: pd.DataFrame) -> dict[str, float]:
    if equity_curve.empty or len(equity_curve) < 2:
        return {}

    equity = equity_curve.set_index("date")["equity"]
    returns = equity.pct_change().dropna()
    total_return = equity.iloc[-1] / equity.iloc[0] - 1.0
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0
    vol = returns.std() * (252 ** 0.5)
    sharpe = (returns.mean() * 252) / vol if vol > 0 else 0.0
    drawdown = equity / equity.cummax() - 1.0
    return {
        "total_return": float(total_return),
        "cagr": float(cagr),
        "annual_volatility": float(vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(drawdown.min()),
    }
