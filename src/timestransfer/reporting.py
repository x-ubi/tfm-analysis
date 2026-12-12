from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASELINE_MODEL = "seasonal_naive"


def write_reporting_outputs(metrics: pd.DataFrame, outputs_dir: str | Path) -> dict[str, Path]:
    """Write the per-task scores relative to SeasonalNaive, their aggregate, and the spread
    of the window-level scores."""
    metrics_dir = Path(outputs_dir) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    overall = metrics[(metrics["scope"] == "overall") & (metrics["status"] == "ok")].copy()
    window_metrics = metrics[(metrics["scope"] == "window") & (metrics["status"] == "ok")].copy()

    paths = {
        "relative_to_seasonal_naive": metrics_dir / "relative_to_seasonal_naive.csv",
        "aggregate_relative_scores": metrics_dir / "aggregate_relative_scores.csv",
        "window_spread": metrics_dir / "window_spread.csv",
    }
    relative = relative_scores(overall)
    relative.to_csv(paths["relative_to_seasonal_naive"], index=False)
    aggregate_relative_scores(relative).to_csv(paths["aggregate_relative_scores"], index=False)
    window_spread(window_metrics).to_csv(paths["window_spread"], index=False)
    return paths


def relative_scores(
    overall: pd.DataFrame,
    metrics: tuple[str, ...] = ("mase", "mae"),
    baseline: str = BASELINE_MODEL,
) -> pd.DataFrame:
    """Per-task score of each model divided by the SeasonalNaive score on the same task."""
    columns = ["dataset", "model", *[f"relative_{metric}" for metric in metrics]]
    if overall.empty or baseline not in set(overall["model"]):
        return pd.DataFrame(columns=columns)
    base = overall[overall["model"] == baseline].set_index("dataset")
    rows = []
    for record in overall.to_dict("records"):
        if record["dataset"] not in base.index:
            continue
        row = {"dataset": record["dataset"], "model": record["model"]}
        for metric in metrics:
            denominator = float(base.loc[record["dataset"], metric])
            row[f"relative_{metric}"] = (
                float(record[metric]) / denominator if denominator > 0 else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def aggregate_relative_scores(relative: pd.DataFrame) -> pd.DataFrame:
    """Geometric mean of per-task relative scores (the Chronos / TabPFN-TS aggregate).

    Averages only over tasks where the model has a score; ``n_tasks`` records how many,
    so models with skipped or failed tasks are not silently compared on a different set.
    """
    metric_columns = [column for column in relative.columns if column.startswith("relative_")]
    columns = ["model", "n_tasks", *[f"geomean_{column}" for column in metric_columns]]
    if relative.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for model, group in relative.groupby("model", sort=True):
        row: dict[str, object] = {"model": model, "n_tasks": int(len(group))}
        for column in metric_columns:
            values = group[column].to_numpy(dtype=float)
            valid = np.isfinite(values) & (values > 0)
            row[f"geomean_{column}"] = (
                float(np.exp(np.mean(np.log(values[valid])))) if valid.any() else np.nan
            )
        rows.append(row)
    sort_column = f"geomean_{metric_columns[0]}" if metric_columns else "model"
    return pd.DataFrame(rows, columns=columns).sort_values(sort_column).reset_index(drop=True)


def window_spread(
    window_metrics: pd.DataFrame, metrics: tuple[str, ...] = ("mase", "smape")
) -> pd.DataFrame:
    """Mean, standard deviation, min and max of window-level scores per task and model."""
    columns = ["dataset", "model", "n_windows"] + [
        f"{metric}_{stat}" for metric in metrics for stat in ("mean", "std", "min", "max")
    ]
    if window_metrics.empty:
        return pd.DataFrame(columns=columns)
    grouped = window_metrics.groupby(["dataset", "model"], sort=True)
    out = grouped.size().rename("n_windows").to_frame()
    for metric in metrics:
        stats = grouped[metric].agg(["mean", "std", "min", "max"])
        stats.columns = [f"{metric}_{stat}" for stat in stats.columns]
        out = out.join(stats)
    return out.reset_index().loc[:, columns]
