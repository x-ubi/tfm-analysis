from __future__ import annotations

from pathlib import Path

import pandas as pd

from timestransfer.series_features import FEATURE_COLUMNS


def join_features_and_metrics(features: pd.DataFrame, series_metrics: pd.DataFrame) -> pd.DataFrame:
    """Join per-series features (with a dataset column) onto scope="series" metric rows."""
    return series_metrics.merge(features, on=["dataset", "unique_id"], how="inner")


def spearman_correlations(
    joined: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
    metric: str = "smape",
    min_series: int = 3,
) -> pd.DataFrame:
    """Spearman rho of each series feature vs the per-series metric, per model.

    Computed pooled across datasets (dataset="all") and per dataset. Rows with fewer
    than min_series valid (feature, metric) pairs get NaN rho.
    """
    feature_columns = feature_columns or FEATURE_COLUMNS
    rows: list[dict[str, object]] = []
    datasets = ["all", *sorted(joined["dataset"].astype(str).unique())]
    for dataset in datasets:
        subset = joined if dataset == "all" else joined[joined["dataset"] == dataset]
        for model, model_group in subset.groupby("model", sort=True):
            for feature in feature_columns:
                valid = model_group.loc[:, [feature, metric]].dropna()
                if len(valid) >= min_series and valid[feature].nunique() > 1:
                    rho = float(valid[feature].corr(valid[metric], method="spearman"))
                else:
                    rho = float("nan")
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "feature": feature,
                        "metric": metric,
                        "spearman_rho": rho,
                        "n_series": int(len(valid)),
                    }
                )
    return pd.DataFrame(rows)


def write_analysis_outputs(
    joined: pd.DataFrame,
    *,
    output_dir: str | Path,
    feature_columns: list[str] | None = None,
    metric: str = "smape",
) -> dict[str, Path]:
    """Write the joined table and the feature-metric correlation table."""
    feature_columns = feature_columns or FEATURE_COLUMNS
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    joined_path = output_dir / "series_features_with_metrics.csv"
    joined.to_csv(joined_path, index=False)

    correlations = spearman_correlations(joined, feature_columns=feature_columns, metric=metric)
    correlations_path = output_dir / "feature_metric_correlations.csv"
    correlations.to_csv(correlations_path, index=False)

    return {"joined": joined_path, "correlations": correlations_path}
