from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
from tqdm import tqdm

from timestransfer.config import dataset_configs, enabled_model_names, load_config
from timestransfer.data import DatasetSplit, load_dataset, rolling_origin_splits, select_series
from timestransfer.features import FeatureBundle, build_lag_feature_bundle
from timestransfer.metadata import build_environment_metadata, write_json
from timestransfer.metrics import compute_metric_rows, failure_metric_row, seasonal_naive_scales
from timestransfer.models import (
    ModelRunResult,
    run_chronos2,
    run_linear_regression,
    run_prophet,
    run_statsforecast_model,
    run_tabpfn_ts,
    run_timesfm_2p5,
)
from timestransfer.reporting import write_reporting_outputs


@dataclass(frozen=True)
class DatasetRunContext:
    dataset_name: str
    dataset_config: dict[str, Any]
    horizon: int
    seasonality: int
    freq: str | int
    split: DatasetSplit
    bundle: FeatureBundle | None
    seed: int
    window: int = 0


ModelEntryRunner = Callable[[str, dict[str, Any], DatasetRunContext], ModelRunResult]

_TIMESFM_FLAG_KEYS = (
    "normalize_inputs",
    "use_continuous_quantile_head",
    "force_flip_invariance",
    "infer_is_positive",
    "fix_quantile_crossing",
)
_TIMESFM_INT_KEYS = ("per_core_batch_size",)

_STATSFORECAST_RESERVED_KEYS = {
    "enabled",
    "runner",
    "estimator",
    "n_jobs",
    "season_length",
    "max_train_length",
    "max_season_length",
}


def _run_linear_regression_entry(
    model_name: str, model_cfg: dict[str, Any], ctx: DatasetRunContext
) -> ModelRunResult:
    return run_linear_regression(ctx.bundle, ctx.dataset_name, model_name=model_name)


def _run_tabpfn_ts_entry(
    model_name: str, model_cfg: dict[str, Any], ctx: DatasetRunContext
) -> ModelRunResult:
    model_version = model_cfg.get("model_version")
    return run_tabpfn_ts(
        ctx.split.train,
        ctx.split.test,
        ctx.dataset_name,
        model_name=model_name,
        horizon=ctx.horizon,
        time_freq=str(ctx.dataset_config.get("time_freq", ctx.freq)),
        model_version=str(model_version) if model_version is not None else None,
        max_context_length=int(model_cfg.get("max_context_length", 32768)),
        output_selection=str(model_cfg.get("output_selection", "median")),
        quantile_levels=_quantile_levels(model_cfg),
    )


def _run_timesfm_entry(
    model_name: str, model_cfg: dict[str, Any], ctx: DatasetRunContext
) -> ModelRunResult:
    overrides: dict[str, Any] = {
        key: bool(model_cfg[key]) for key in _TIMESFM_FLAG_KEYS if key in model_cfg
    }
    overrides.update({key: int(model_cfg[key]) for key in _TIMESFM_INT_KEYS if key in model_cfg})
    return run_timesfm_2p5(
        ctx.split.train,
        ctx.split.test,
        ctx.dataset_name,
        model_name=model_name,
        model_id=str(model_cfg.get("model_id", "google/timesfm-2.5-200m-pytorch")),
        max_context=int(model_cfg.get("max_context", 1024)),
        max_horizon=int(model_cfg.get("max_horizon", ctx.horizon)),
        horizon=ctx.horizon,
        forecast_config_overrides=overrides or None,
        revision=_optional_str(model_cfg.get("revision")),
        quantile_levels=_quantile_levels(model_cfg),
    )


_PROPHET_RESERVED_KEYS = {"enabled", "runner", "n_jobs", "max_train_length"}


def _run_prophet_entry(
    model_name: str, model_cfg: dict[str, Any], ctx: DatasetRunContext
) -> ModelRunResult:
    max_train_length = model_cfg.get("max_train_length", 4320)
    return run_prophet(
        ctx.split.train,
        ctx.split.test,
        ctx.dataset_name,
        model_name=model_name,
        horizon=ctx.horizon,
        time_freq=str(ctx.dataset_config.get("time_freq", ctx.freq)),
        max_train_length=int(max_train_length) if max_train_length is not None else None,
        n_jobs=int(model_cfg.get("n_jobs", 1)),
        model_kwargs={
            key: value for key, value in model_cfg.items() if key not in _PROPHET_RESERVED_KEYS
        },
    )


def _run_chronos_entry(
    model_name: str, model_cfg: dict[str, Any], ctx: DatasetRunContext
) -> ModelRunResult:
    return run_chronos2(
        ctx.split.train,
        ctx.split.test,
        ctx.dataset_name,
        model_name=model_name,
        horizon=ctx.horizon,
        model_id=str(model_cfg.get("model_id", "amazon/chronos-2")),
        revision=_optional_str(model_cfg.get("revision")),
        context_length=int(model_cfg.get("context_length", 8192)),
        batch_size=int(model_cfg.get("batch_size", 100)),
        device_map=str(model_cfg.get("device_map", "cuda")),
        quantile_levels=_quantile_levels(model_cfg),
    )


def _make_statsforecast_entry(estimator: str) -> ModelEntryRunner:
    def _entry(
        model_name: str, model_cfg: dict[str, Any], ctx: DatasetRunContext
    ) -> ModelRunResult:
        max_train_length = model_cfg.get("max_train_length")
        season_length = int(model_cfg.get("season_length", ctx.seasonality))
        max_season_length = model_cfg.get("max_season_length")
        if max_season_length is not None and season_length > int(max_season_length):
            return ModelRunResult(
                model=model_name,
                status="skipped",
                forecasts=None,
                details={
                    "estimator": estimator,
                    "message": (
                        f"Skipped: season_length {season_length} exceeds max_season_length "
                        f"{int(max_season_length)} (seasonal search infeasible at this period)."
                    ),
                },
            )
        return run_statsforecast_model(
            ctx.split.train,
            ctx.split.test,
            ctx.dataset_name,
            model_name=model_name,
            estimator=estimator,
            horizon=ctx.horizon,
            seasonality=int(model_cfg.get("season_length", ctx.seasonality)),
            freq=ctx.freq,
            n_jobs=int(model_cfg.get("n_jobs", -1)),
            max_train_length=int(max_train_length) if max_train_length is not None else None,
            model_kwargs={
                key: value
                for key, value in model_cfg.items()
                if key not in _STATSFORECAST_RESERVED_KEYS
            },
        )

    return _entry


_LAG_FEATURE_RUNNERS = {"linear_regression"}

MODEL_RUNNERS: dict[str, ModelEntryRunner] = {
    "linear_regression": _run_linear_regression_entry,
    "tabpfn_ts": _run_tabpfn_ts_entry,
    "timesfm_2p5": _run_timesfm_entry,
    "auto_arima": _make_statsforecast_entry("AutoARIMA"),
    "seasonal_naive": _make_statsforecast_entry("SeasonalNaive"),
    "auto_ets": _make_statsforecast_entry("AutoETS"),
    "auto_theta": _make_statsforecast_entry("AutoTheta"),
    "prophet": _run_prophet_entry,
    "chronos2": _run_chronos_entry,
}


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)


def _estimated_series_windows(
    dataset_config: dict[str, Any], project: dict[str, Any], series_limit: int | None
) -> int:
    n_windows = int(dataset_config.get("n_windows", project.get("n_windows", 1)))
    n_series = int(dataset_config.get("expected_n_series") or 0)
    limit = dataset_config.get("series_limit", 32) if series_limit is None else series_limit
    if limit is not None and n_series:
        n_series = min(n_series, int(limit))
    return n_series * n_windows


def _format_duration(seconds: float) -> str:
    hours, remainder = divmod(int(seconds), 3600)
    return f"{hours}h{remainder // 60:02d}m{remainder % 60:02d}s"


def _quantile_levels(model_cfg: dict[str, Any]) -> list[float] | None:
    levels = model_cfg.get("quantile_levels")
    return None if not levels else [float(level) for level in levels]


def _difference_lag(model_cfg: dict[str, Any], ctx: DatasetRunContext) -> int | None:
    """``difference_lag``: an integer lag, or "season" for the task's seasonality."""
    lag = model_cfg.get("difference_lag")
    if lag is None:
        return None
    lag = ctx.seasonality if lag == "season" else int(lag)
    if lag < 1:
        raise ValueError(f"difference_lag must be at least 1, got {lag}.")
    return lag


def difference_train(train: pd.DataFrame, lag: int) -> pd.DataFrame:
    """y_t - y_{t-lag} per series; the first ``lag`` points of each series are dropped."""
    train = train.sort_values(["unique_id", "ds"])
    diffed = train.assign(y=train.groupby("unique_id", sort=False)["y"].diff(lag))
    return diffed.dropna(subset=["y"]).reset_index(drop=True)


def integrate_forecasts(
    forecasts: pd.DataFrame, train: pd.DataFrame, lag: int
) -> pd.DataFrame:
    """Undo ``difference_train`` on point forecasts: y_hat[T+h] = y[T+h-lag] + d_hat[h],
    where y[T+h-lag] is observed for h <= lag and forecast otherwise. Quantile columns are
    dropped (cumulated quantiles are not quantiles of the cumulated series); forecasts are
    clipped at zero when the series' training history is nonnegative, as in the runners."""
    history = {
        str(unique_id): group.sort_values("ds")["y"].to_numpy(dtype=float)
        for unique_id, group in train.groupby("unique_id", sort=False)
    }
    out = forecasts.drop(columns=[c for c in forecasts.columns if c.startswith("q")])
    out = out.sort_values(["unique_id", "horizon"]).reset_index(drop=True)
    values = out["y_pred"].to_numpy(dtype=float).copy()
    for unique_id, index in out.groupby("unique_id", sort=False).indices.items():
        past = history[str(unique_id)]
        level = list(past[-lag:])
        for position in index:  # rows are in horizon order within the series
            level.append(level[-lag] + values[position])
            values[position] = level[-1]
        if np.nanmin(past) >= 0:
            values[index] = np.maximum(values[index], 0.0)
    return out.assign(y_pred=values)


def _dispatch_model(
    model_name: str, model_cfg: dict[str, Any], ctx: DatasetRunContext
) -> ModelRunResult:
    lag = _difference_lag(model_cfg, ctx) if ctx is not None else None
    if lag is not None:
        inner_cfg = {k: v for k, v in model_cfg.items() if k != "difference_lag"}
        inner_ctx = replace(ctx, split=replace(ctx.split, train=difference_train(ctx.split.train, lag)))
        result = _dispatch_model(model_name, inner_cfg, inner_ctx)
        if result.status != "ok" or result.forecasts is None:
            return result
        return replace(
            result,
            forecasts=integrate_forecasts(result.forecasts, ctx.split.train, lag),
            details={**result.details, "difference_lag": lag},
        )
    runner_key = str(model_cfg.get("runner", model_name))
    if runner_key not in MODEL_RUNNERS:
        raise ValueError(
            f"Unknown model runner {runner_key!r} for model {model_name!r}. "
            f"Known runners: {sorted(MODEL_RUNNERS)}"
        )
    return MODEL_RUNNERS[runner_key](model_name, model_cfg, ctx)


def run_benchmark(
    config_path: str | Path,
    model_names: list[str] | None = None,
    series_limit: int | None = None,
    dataset_names: list[str] | None = None,
    outputs_dir: str | Path | None = None,
    progress: bool = False,
) -> dict[str, Path]:
    """Run every requested model on every dataset window and write outputs.

    ``progress`` shows a bar on stdout counting series-windows (cost scales with the
    series count, not the window count) and one timing line per completed window.
    """
    config = load_config(config_path)
    project = config.setdefault("project", {})
    if outputs_dir is not None:
        # Recorded in the metadata config so the run documents where it wrote.
        project["outputs_dir"] = str(outputs_dir)
    model_config = config.get("models", {})

    data_dir = Path(project.get("data_dir", "data"))
    outputs_dir = Path(project.get("outputs_dir", "outputs"))
    forecasts_dir = outputs_dir / "forecasts"
    metrics_dir = outputs_dir / "metrics"
    metadata_dir = outputs_dir / "metadata"
    for path in (forecasts_dir, metrics_dir, metadata_dir):
        path.mkdir(parents=True, exist_ok=True)

    seed = int(project.get("seed", 42))

    configured_datasets = dataset_configs(config)
    if dataset_names:
        requested = set(dataset_names)
        configured_datasets = [
            dataset for dataset in configured_datasets if str(dataset.get("name")) in requested
        ]
        missing = requested - {str(dataset.get("name")) for dataset in configured_datasets}
        if missing:
            raise ValueError(f"Unknown dataset name(s): {sorted(missing)}")

    requested_models = model_names or enabled_model_names(config)
    unknown_models = [name for name in requested_models if name not in model_config]
    if unknown_models:
        raise ValueError(
            f"Unknown model name(s): {sorted(unknown_models)}. "
            f"Configured models: {sorted(model_config)}"
        )

    forecast_frames: list[pd.DataFrame] = []
    metric_frames: list[pd.DataFrame] = []
    mase_scale_frames: list[pd.DataFrame] = []
    model_statuses: dict[str, dict[str, dict[str, Any]]] = {}
    dataset_summaries: list[dict[str, Any]] = []

    # Totals come from expected_n_series and are corrected as each dataset loads.
    estimated_work = {
        str(dataset.get("name")): _estimated_series_windows(dataset, project, series_limit)
        for dataset in configured_datasets
    }
    progress_bar = tqdm(
        total=sum(estimated_work.values()),
        unit="series-window",
        file=sys.stdout,
        disable=not progress,
        smoothing=0.0,
        dynamic_ncols=True,
    )
    run_start = time.monotonic()
    # Lag features cost 7-15 s per window and only the pooled regression reads them.
    needs_lag_features = any(
        str(model_config.get(name, {}).get("runner", name)) in _LAG_FEATURE_RUNNERS
        for name in requested_models
    )

    for dataset_config in configured_datasets:
        dataset_name = str(dataset_config.get("name", "m4_hourly"))
        horizon = int(dataset_config.get("horizon", 48))
        seasonality = int(dataset_config.get("seasonality", 24))
        configured_series_limit = dataset_config.get("series_limit", 32)
        effective_series_limit = configured_series_limit if series_limit is None else series_limit
        feature_config = dataset_config["features"]

        full_df = load_dataset(data_dir=data_dir, dataset_config=dataset_config)
        df = select_series(full_df, effective_series_limit)
        n_windows = int(dataset_config.get("n_windows", project.get("n_windows", 1)))
        n_series = int(df["unique_id"].nunique())
        progress_bar.total += n_series * n_windows - estimated_work[dataset_name]
        progress_bar.set_description(dataset_name)
        window_stride = dataset_config.get("window_stride", project.get("window_stride"))
        splits = rolling_origin_splits(
            df,
            horizon=horizon,
            n_windows=n_windows,
            stride=int(window_stride) if window_stride is not None else None,
        )
        mase_seasonality = int(dataset_config.get("mase_seasonality", seasonality))

        window_results: dict[str, list[ModelRunResult]] = {name: [] for name in requested_models}
        model_seconds: dict[str, float] = {name: 0.0 for name in requested_models}
        bundle_rows: list[int] = []
        feature_columns: list[str] = []
        for window, split in enumerate(splits):
            window_scales = seasonal_naive_scales(split.train, mase_seasonality)
            window_scales.insert(0, "window", window)
            window_scales.insert(0, "dataset", dataset_name)
            mase_scale_frames.append(window_scales)

            bundle = None
            if needs_lag_features:
                bundle = build_lag_feature_bundle(
                    split.train,
                    split.test,
                    horizon=horizon,
                    seasonality=seasonality,
                    lags=[int(lag) for lag in feature_config["lags"]],
                    train_row_cap=feature_config.get("train_row_cap"),
                    seed=seed,
                )
                bundle_rows.append(int(len(bundle.X_train)))
                feature_columns = bundle.feature_columns

            ctx = DatasetRunContext(
                dataset_name=dataset_name,
                dataset_config=dataset_config,
                horizon=horizon,
                seasonality=seasonality,
                freq=dataset_config.get("freq", 1),
                split=split,
                bundle=bundle,
                seed=seed,
                window=window,
            )
            timings = []
            for model_name in requested_models:
                model_start = time.monotonic()
                result = _dispatch_model(model_name, model_config.get(model_name, {}), ctx)
                seconds = time.monotonic() - model_start
                model_seconds[model_name] += seconds
                window_results[model_name].append(result)
                timings.append(f"{model_name} {result.status} {seconds:.1f}s")
            progress_bar.update(n_series)
            if progress:
                progress_bar.write(
                    f"[{dataset_name}] window {window + 1}/{n_windows} | {n_series} series | "
                    f"{', '.join(timings)} | elapsed "
                    f"{_format_duration(time.monotonic() - run_start)}",
                    file=sys.stdout,
                )

        model_statuses[dataset_name] = {}
        for model_name, results in window_results.items():
            # A model is scored on a task only if every window succeeded; partial pooling
            # would compare models on different windows.
            first_bad = next((r for r in results if r.status != "ok"), None)
            status = "ok" if first_bad is None else first_bad.status
            model_statuses[dataset_name][model_name] = {
                "status": status,
                "n_windows": len(results),
                "n_windows_ok": sum(r.status == "ok" for r in results),
                "runtime_seconds": round(model_seconds[model_name], 1),
                **results[0].details,
                **({} if first_bad is None else first_bad.details),
            }
            if first_bad is not None:
                metric_frames.append(
                    pd.DataFrame(
                        [
                            failure_metric_row(
                                dataset=dataset_name,
                                model=model_name,
                                error=first_bad.details.get(
                                    "error", first_bad.details.get("message", "")
                                ),
                                forecast_horizon=horizon,
                                status=first_bad.status,
                            )
                        ]
                    )
                )
                continue
            frames = []
            for window, result in enumerate(results):
                frame = result.forecasts.copy()
                frame["window"] = window
                frame["forecast_horizon"] = horizon
                frames.append(frame)
            result_forecasts = pd.concat(frames, ignore_index=True)
            forecast_frames.append(result_forecasts)
            forecast_path = forecasts_dir / f"{dataset_name}_{model_name}.parquet"
            result_forecasts.to_parquet(forecast_path, index=False)

        dataset_summaries.append(
            {
                "name": dataset_name,
                "loader": dataset_config.get("loader", dataset_config.get("name")),
                "group": dataset_config.get("group"),
                "horizon": horizon,
                "seasonality": seasonality,
                "freq": dataset_config.get("freq", 1),
                "n_windows": n_windows,
                "window_stride": int(window_stride) if window_stride is not None else horizon,
                "full_series_count": int(full_df["unique_id"].nunique()),
                "evaluated_series_count": int(df["unique_id"].nunique()),
                "series_limit": effective_series_limit,
                "train_rows_final_window": int(len(splits[0].train)),
                "test_rows_per_window": int(len(splits[0].test)),
                "lag_feature_train_rows_per_window": bundle_rows,
                "lag_feature_columns": feature_columns,
            }
        )

    progress_bar.close()
    mase_scales = pd.concat(mase_scale_frames, ignore_index=True) if mase_scale_frames else None
    if mase_scales is not None:
        mase_scales.to_csv(metrics_dir / "mase_scales.csv", index=False)

    if forecast_frames:
        all_forecasts = pd.concat(forecast_frames, ignore_index=True)
        all_forecasts_for_write = all_forecasts.copy()
        all_forecasts_for_write["ds"] = all_forecasts_for_write["ds"].astype(str)
        all_forecasts_for_write.to_parquet(
            forecasts_dir / "all_datasets_all_models.parquet",
            index=False,
        )
        metric_frames.insert(0, compute_metric_rows(all_forecasts, mase_scales=mase_scales))

    metrics = pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    metrics_path = metrics_dir / "metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    report_paths = write_reporting_outputs(metrics, outputs_dir)

    metadata = build_environment_metadata(
        config=config,
        dataset_summary=dataset_summaries,
        model_statuses=model_statuses,
    )
    metadata_path = metadata_dir / "environment.json"
    write_json(metadata_path, metadata)

    return {
        "metrics": metrics_path,
        "metadata": metadata_path,
        "forecasts": forecasts_dir,
        **{name: path for name, path in report_paths.items() if path is not None},
    }
