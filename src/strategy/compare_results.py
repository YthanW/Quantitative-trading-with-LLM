from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def compare_results(baseline_dir: Path, experiment_dir: Path, output_path: Path) -> dict:
    baseline_summary = read_summary(baseline_dir)
    experiment_summary = read_summary(experiment_dir)
    holdings_diff = compare_holdings(baseline_dir, experiment_dir)
    score_diff = compare_scores(baseline_dir, experiment_dir)

    report = {
        "baseline_dir": str(baseline_dir),
        "experiment_dir": str(experiment_dir),
        "metric_diff": metric_diff(baseline_summary, experiment_summary),
        "holding_changes": holdings_diff,
        "score_changes": score_diff,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"wrote {output_path}")
    return report


def read_summary(result_dir: Path) -> dict:
    path = result_dir / "summary.csv"
    if path.exists() and path.stat().st_size > 0:
        return pd.read_csv(path).iloc[0].to_dict()
    metrics_path = result_dir / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as handle:
            return json.load(handle).get("summary", {})
    return {}


def metric_diff(base: dict, exp: dict) -> dict:
    keys = sorted(set(base) | set(exp))
    out = {}
    for key in keys:
        base_val = base.get(key)
        exp_val = exp.get(key)
        if is_number(base_val) and is_number(exp_val):
            out[key] = float(exp_val) - float(base_val)
    return out


def compare_holdings(baseline_dir: Path, experiment_dir: Path) -> list[dict]:
    base = selected_by_date(baseline_dir / "selection_snapshots.csv")
    exp = selected_by_date(experiment_dir / "selection_snapshots.csv")
    rows = []
    for dt in sorted(set(base) | set(exp)):
        base_set = base.get(dt, set())
        exp_set = exp.get(dt, set())
        rows.append(
            {
                "date": dt,
                "added": sorted(exp_set - base_set),
                "removed": sorted(base_set - exp_set),
                "unchanged_count": len(base_set & exp_set),
            }
        )
    return rows


def selected_by_date(path: Path) -> dict[str, set[str]]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    df = pd.read_csv(path)
    if df.empty or "selected" not in df.columns:
        return {}
    selected = df[df["selected"].astype(str).str.lower() == "true"]
    return {
        dt: set(group["ticker"].astype(str))
        for dt, group in selected.groupby("as_of_date")
    }


def compare_scores(baseline_dir: Path, experiment_dir: Path) -> list[dict]:
    base_path = baseline_dir / "selection_snapshots.csv"
    exp_path = experiment_dir / "selection_snapshots.csv"
    if not base_path.exists() or not exp_path.exists():
        return []

    base = pd.read_csv(base_path)
    exp = pd.read_csv(exp_path)
    needed = {"as_of_date", "ticker", "final_score"}
    if not needed.issubset(base.columns) or not needed.issubset(exp.columns):
        return []

    merged = base[["as_of_date", "ticker", "final_score"]].merge(
        exp[["as_of_date", "ticker", "final_score", "sentiment_signal", "sentiment_event_count"]],
        on=["as_of_date", "ticker"],
        suffixes=("_baseline", "_experiment"),
    )
    for col in ["final_score_baseline", "final_score_experiment", "sentiment_signal", "sentiment_event_count"]:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    merged["score_delta"] = merged["final_score_experiment"] - merged["final_score_baseline"]
    changed = merged[merged["score_delta"].abs() > 1e-12].copy()
    changed = changed.sort_values("score_delta", key=lambda s: s.abs(), ascending=False)
    return changed.head(25).to_dict(orient="records")


def is_number(value) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two backtest result directories.")
    parser.add_argument("--baseline", required=True, help="Baseline result directory.")
    parser.add_argument("--experiment", required=True, help="Experiment result directory.")
    parser.add_argument("--output", default="data/results/comparison.json", help="Output JSON path.")
    args = parser.parse_args()

    compare_results(Path(args.baseline), Path(args.experiment), Path(args.output))


if __name__ == "__main__":
    main()

