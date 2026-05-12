from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import StrategyConfig
from .sentiment import aggregate_sentiment


@dataclass(frozen=True)
class SelectionResult:
    selected: pd.DataFrame
    snapshot: pd.DataFrame
    diagnostics: dict[str, int | float | str]


def select_candidates(
    fundamentals: pd.DataFrame,
    as_of_date,
    config: StrategyConfig,
    sentiment: pd.DataFrame | None = None,
) -> pd.DataFrame:
    return select_candidates_with_diagnostics(fundamentals, as_of_date, config, sentiment=sentiment).selected


def select_candidates_with_diagnostics(
    fundamentals: pd.DataFrame,
    as_of_date,
    config: StrategyConfig,
    sentiment: pd.DataFrame | None = None,
) -> SelectionResult:
    snapshot = latest_fundamental_snapshot(fundamentals, as_of_date)
    if snapshot.empty:
        return SelectionResult(
            selected=snapshot,
            snapshot=snapshot,
            diagnostics={"date": str(pd.Timestamp(as_of_date).date()), "raw_count": 0, "selected_count": 0},
        )

    clean = snapshot.copy()
    clean = clean[
        (clean["pb_ratio"] > 0)
        & (clean["pe_ratio"] > 0)
        & (clean["dividend_yield"] >= 0)
        & (clean["current_liabilities"] > 0)
        & (clean["total_assets"] > 0)
    ].copy()
    if clean.empty:
        return SelectionResult(
            selected=clean,
            snapshot=clean,
            diagnostics={
                "date": str(pd.Timestamp(as_of_date).date()),
                "raw_count": len(snapshot),
                "clean_count": 0,
                "selected_count": 0,
            },
        )

    clean["current_ratio"] = clean["current_assets"] / clean["current_liabilities"]
    clean["debt_asset"] = clean["total_liabilities"] / clean["total_assets"]

    thresholds = (
        clean.groupby("industry", dropna=False)
        .agg(
            pb_q=("pb_ratio", lambda s: s.quantile(config.pb_quantile)),
            pe_q=("pe_ratio", lambda s: s.quantile(config.pe_quantile)),
            dy_q=("dividend_yield", lambda s: s.quantile(config.dividend_yield_quantile)),
        )
        .reset_index()
    )
    clean = clean.merge(thresholds, on="industry", how="left")

    debt_median = clean["debt_asset"].median()
    clean["pass_pb"] = clean["pb_ratio"] <= clean["pb_q"]
    clean["pass_pe"] = clean["pe_ratio"] <= clean["pe_q"]
    clean["pass_dividend_yield"] = clean["dividend_yield"] >= clean["dy_q"]
    clean["value_pass_count"] = (
        clean["pass_pb"].astype(int)
        + clean["pass_pe"].astype(int)
        + clean["pass_dividend_yield"].astype(int)
    )
    clean["pass_current_ratio"] = clean["current_ratio"] > config.min_current_ratio
    clean["pass_debt_asset"] = (clean["debt_asset"] < debt_median) if config.use_debt_asset_filter else True
    clean["pass_roe"] = (
        (clean["roe_t1"] > 0) & (clean["roe_t2"] > 0) & (clean["roe_t3"] > 0)
        if config.require_positive_roe
        else True
    )
    clean["pass_all"] = (
        (clean["value_pass_count"] >= config.min_value_pass_count)
        & clean["pass_current_ratio"]
        & clean["pass_debt_asset"]
        & clean["pass_roe"]
    )

    selected = clean[clean["pass_all"]].copy()
    if selected.empty:
        return SelectionResult(
            selected=selected,
            snapshot=clean.assign(as_of_date=pd.Timestamp(as_of_date).date().isoformat()),
            diagnostics=_diagnostics(clean, as_of_date, selected_count=0, config=config),
        )

    selected["value_quality_score"] = rank_value_quality(selected)
    selected = apply_sentiment_adjustment(selected, sentiment, as_of_date, config)
    selected = selected.sort_values(["final_score", "value_quality_score", "ticker"]).head(config.stock_count)
    snapshot_out = clean.assign(as_of_date=pd.Timestamp(as_of_date).date().isoformat())
    snapshot_out = snapshot_out.merge(
        selected[
            [
                "ticker",
                "value_quality_score",
                "sentiment_signal",
                "sentiment_event_count",
                "sentiment_avg_confidence",
                "final_score",
            ]
        ].assign(selected=True),
        on="ticker",
        how="left",
    )
    snapshot_out["selected"] = snapshot_out["selected"].fillna(False)
    for col, default in {
        "sentiment_signal": 0.0,
        "sentiment_event_count": 0,
        "sentiment_avg_confidence": 0.0,
        "final_score": np.nan,
    }.items():
        if col in snapshot_out.columns:
            snapshot_out[col] = snapshot_out[col].fillna(default)
    return SelectionResult(
        selected=selected,
        snapshot=snapshot_out,
        diagnostics=_diagnostics(clean, as_of_date, selected_count=len(selected), config=config),
    )


def latest_fundamental_snapshot(fundamentals: pd.DataFrame, as_of_date) -> pd.DataFrame:
    eligible = fundamentals[fundamentals["date"] <= pd.Timestamp(as_of_date)].copy()
    if eligible.empty:
        return eligible
    idx = eligible.groupby("ticker")["date"].idxmax()
    return eligible.loc[idx].reset_index(drop=True)


def rank_value_quality(df: pd.DataFrame) -> pd.Series:
    pe_rank = df["pe_ratio"].rank(pct=True, ascending=True)
    pb_rank = df["pb_ratio"].rank(pct=True, ascending=True)
    dy_rank = df["dividend_yield"].rank(pct=True, ascending=False)
    debt_rank = df["debt_asset"].rank(pct=True, ascending=True)
    roe_avg = df[["roe_t1", "roe_t2", "roe_t3"]].mean(axis=1)
    roe_rank = roe_avg.rank(pct=True, ascending=False)
    return np.mean([pe_rank, pb_rank, dy_rank, debt_rank, roe_rank], axis=0)


def apply_sentiment_adjustment(
    selected: pd.DataFrame,
    sentiment: pd.DataFrame | None,
    as_of_date,
    config: StrategyConfig,
) -> pd.DataFrame:
    out = selected.copy()
    signals = aggregate_sentiment(
        sentiment=sentiment if sentiment is not None else pd.DataFrame(),
        tickers=out["ticker"].tolist(),
        as_of_date=as_of_date,
        lookback_days=config.sentiment_lookback_days,
    )
    out = out.merge(signals, on="ticker", how="left")
    out["sentiment_signal"] = out["sentiment_signal"].fillna(0.0)
    out["sentiment_event_count"] = out["sentiment_event_count"].fillna(0).astype(int)
    out["sentiment_avg_confidence"] = out.get("sentiment_avg_confidence", 0.0)
    out["final_score"] = out["value_quality_score"] - (config.sentiment_weight * out["sentiment_signal"])
    return out


def _diagnostics(clean: pd.DataFrame, as_of_date, selected_count: int, config: StrategyConfig) -> dict[str, int | float | str]:
    return {
        "date": str(pd.Timestamp(as_of_date).date()),
        "clean_count": len(clean),
        "pass_pb_count": int(clean["pass_pb"].sum()),
        "pass_pe_count": int(clean["pass_pe"].sum()),
        "pass_dividend_yield_count": int(clean["pass_dividend_yield"].sum()),
        "min_value_pass_count": config.min_value_pass_count,
        "min_current_ratio": config.min_current_ratio,
        "use_debt_asset_filter": str(config.use_debt_asset_filter),
        "require_positive_roe": str(config.require_positive_roe),
        "pass_current_ratio_count": int(clean["pass_current_ratio"].sum()),
        "pass_debt_asset_count": int(clean["pass_debt_asset"].sum()),
        "pass_roe_count": int(clean["pass_roe"].sum()),
        "pass_all_count": int(clean["pass_all"].sum()),
        "selected_count": selected_count,
        "stock_count": config.stock_count,
    }
