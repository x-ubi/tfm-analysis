from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from timestransfer.features import FeatureBundle
from timestransfer.metrics import quantile_column


@dataclass(frozen=True)
class ModelRunResult:
    model: str
    status: str
    forecasts: pd.DataFrame | None
    details: dict[str, Any]


def run_linear_regression(
    bundle: FeatureBundle,
    dataset_name: str,
    *,
    model_name: str = "linear_regression",
) -> ModelRunResult:
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", LinearRegression()),
        ]
    )
    pipeline.fit(bundle.X_train, bundle.y_train)
    y_pred_scaled = pipeline.predict(bundle.X_test)
    forecasts = _forecast_frame(
        dataset_name=dataset_name,
        model=model_name,
        test_index=bundle.test_index,
        y_pred_scaled=y_pred_scaled,
    )
    return ModelRunResult(
        model=model_name,
        status="ok",
        forecasts=forecasts,
        details={"estimator": "sklearn.linear_model.LinearRegression"},
    )


_TABPFN_CHECKPOINT_SHA256_CACHE: dict[str, str] = {}


def run_tabpfn_ts(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dataset_name: str,
    *,
    horizon: int,
    time_freq: str,
    model_name: str = "tabpfn_ts",
    model_version: str | None = None,
    max_context_length: int = 32768,
    output_selection: str = "median",
    quantile_levels: Sequence[float] | None = None,
) -> ModelRunResult:
    """Forecast each series with the published TabPFN-TS pipeline (local inference).

    TabPFN-TS fits TabPFN per series on running-index, calendar, and auto-detected
    seasonal features of the timestamps; no lag features. ``model_version=None`` keeps
    the checkpoint pinned by the installed tabpfn-time-series release. ``quantile_levels``
    adds one column per level (see ``_quantile_fields``); the point forecast is unchanged.
    """
    # Checked by tabpfn-common-utils at import/predict time; keep benchmark runs offline.
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    try:
        import tabpfn
        import tabpfn_time_series
        from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline
        from tabpfn_time_series.defaults import TABPFN_MODEL_VERSION
    except Exception as exc:
        return _failed_result(model_name, exc, "TabPFN-TS import failed.")

    try:
        from timestransfer.data import ensure_datetime_ds

        tabpfn_model_config: dict[str, Any] = {}
        resolved_version = model_version or TABPFN_MODEL_VERSION
        if model_version is not None:
            from tabpfn import TabPFNRegressor
            from tabpfn.constants import ModelVersion

            tabpfn_model_config["model_path"] = TabPFNRegressor.create_default_for_version(
                ModelVersion(model_version)
            ).model_path

        pipeline = TabPFNTSPipeline(
            max_context_length=max_context_length,
            tabpfn_mode=TabPFNMode.LOCAL,
            tabpfn_output_selection=output_selection,
            tabpfn_model_config=tabpfn_model_config,
        )

        train_dt, test_dt = ensure_datetime_ds(train_df, test_df, time_freq=time_freq)
        context = train_dt.loc[:, ["unique_id", "ds", "y"]].rename(
            columns={"unique_id": "item_id", "ds": "timestamp", "y": "target"}
        )
        context["item_id"] = context["item_id"].astype(str)
        future = test_dt.loc[:, ["unique_id", "ds"]].rename(
            columns={"unique_id": "item_id", "ds": "timestamp"}
        )
        future["item_id"] = future["item_id"].astype(str)

        levels = _validate_quantile_levels(quantile_levels)
        predictions = pipeline.predict_df(
            context, future_df=future, quantiles=sorted({0.5, *levels})
        )
        predictions = predictions.reset_index()
        pred_groups = {}
        quantile_groups = {}
        for unique_id, group in predictions.groupby("item_id", sort=True):
            group = group.sort_values("timestamp")
            pred_groups[str(unique_id)] = group["target"].to_numpy(dtype=float)
            if levels:
                quantile_groups[str(unique_id)] = _monotone_quantiles(
                    np.column_stack([_tabpfn_quantile_column(group, level) for level in levels])
                )
        train_nonnegative = (
            train_df.groupby("unique_id", sort=True)["y"].min().astype(float).ge(0.0).to_dict()
        )

        rows: list[dict[str, object]] = []
        for unique_id, test_group in test_df.groupby("unique_id", sort=True):
            unique_id = str(unique_id)
            test_group = test_group.sort_values("ds").reset_index(drop=True)
            point_forecast = pred_groups.get(unique_id)
            if point_forecast is None or point_forecast.shape != (horizon,):
                raise ValueError(
                    f"TabPFN-TS returned {None if point_forecast is None else point_forecast.shape} "
                    f"predictions for {unique_id!r}; expected ({horizon},)."
                )
            series_quantiles = quantile_groups.get(unique_id)
            if levels and (series_quantiles is None or len(series_quantiles) != horizon):
                raise ValueError(f"TabPFN-TS returned incomplete quantiles for {unique_id!r}.")
            for h in range(1, horizon + 1):
                y_pred = float(point_forecast[h - 1])
                nonnegative = train_nonnegative.get(unique_id, False)
                if nonnegative:
                    y_pred = max(0.0, y_pred)
                test_row = test_group.iloc[h - 1]
                rows.append(
                    {
                        "dataset": dataset_name,
                        "model": model_name,
                        "unique_id": unique_id,
                        "horizon": h,
                        "ds": test_row["ds"],
                        "y_true": float(test_row["y"]),
                        "y_pred": y_pred,
                        **_quantile_fields(
                            levels,
                            None if series_quantiles is None else series_quantiles[h - 1],
                            nonnegative,
                        ),
                    }
                )

        model_path = Path(pipeline.predictor.inference_routine.__self__.model_config["model_path"])
        return ModelRunResult(
            model=model_name,
            status="ok",
            forecasts=pd.DataFrame(rows),
            details={
                "estimator": "tabpfn_time_series.TabPFNTSPipeline",
                "tabpfn_time_series_version": getattr(tabpfn_time_series, "__version__", "unknown"),
                "tabpfn_version": getattr(tabpfn, "__version__", "unknown"),
                "tabpfn_mode": "local",
                "model_version": resolved_version,
                "checkpoint": model_path.name,
                "checkpoint_sha256": _file_sha256(model_path),
                "max_context_length": max_context_length,
                "temporal_features": [
                    type(feature).__name__
                    for feature in pipeline.feature_transformer.feature_generators
                ],
                "point_forecast": output_selection,
                **_quantile_details(levels),
            },
        )
    except Exception as exc:
        return _failed_result(model_name, exc, "TabPFN-TS load/forecast failed.")


def _tabpfn_quantile_column(predictions: pd.DataFrame, level: float) -> np.ndarray:
    # TabPFN-TS keys quantile columns by the requested float level.
    for key in (level, str(level)):
        if key in predictions.columns:
            return predictions[key].to_numpy(dtype=float)
    raise ValueError(f"TabPFN-TS output has no column for quantile {level}.")


def _file_sha256(path: Path) -> str:
    key = str(path.resolve())
    if key not in _TABPFN_CHECKPOINT_SHA256_CACHE:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        _TABPFN_CHECKPOINT_SHA256_CACHE[key] = digest.hexdigest()
    return _TABPFN_CHECKPOINT_SHA256_CACHE[key]


_TIMESFM_CHECKPOINT_CACHE: dict[str, Any] = {}
_CHRONOS_PIPELINE_CACHE: dict[str, Any] = {}


def run_timesfm_2p5(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dataset_name: str,
    *,
    model_id: str,
    max_context: int,
    max_horizon: int,
    horizon: int,
    model_name: str = "timesfm_2p5",
    forecast_config_overrides: dict[str, Any] | None = None,
    revision: str | None = None,
    quantile_levels: Sequence[float] | None = None,
) -> ModelRunResult:
    """TimesFM 2.5 median forecasts; ``quantile_levels`` (a subset of 0.1..0.9, the
    levels of the quantile head) adds one column per level."""
    try:
        import timesfm
    except Exception as exc:
        return _failed_result(model_name, exc, "TimesFM import failed.")

    try:
        if horizon > max_horizon:
            raise ValueError(
                f"Requested horizon {horizon} exceeds configured max_horizon {max_horizon}."
            )
        levels = _validate_quantile_levels(quantile_levels)
        unsupported = [level for level in levels if level not in _TIMESFM_QUANTILE_CHANNELS]
        if unsupported:
            raise ValueError(
                f"TimesFM 2.5 outputs quantiles {sorted(_TIMESFM_QUANTILE_CHANNELS)}; "
                f"unsupported level(s) {unsupported}."
            )

        cache_key = f"{model_id}@{revision}"
        if cache_key not in _TIMESFM_CHECKPOINT_CACHE:
            _TIMESFM_CHECKPOINT_CACHE[cache_key] = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
                model_id, revision=revision
            )
        model = _TIMESFM_CHECKPOINT_CACHE[cache_key]
        config = _make_timesfm_forecast_config(
            timesfm,
            max_context=max_context,
            max_horizon=max_horizon,
            overrides=forecast_config_overrides,
        )
        model.compile(config)

        inputs: list[np.ndarray] = []
        unique_ids: list[str] = []
        train_nonnegative: dict[str, bool] = {}
        for unique_id, group in train_df.sort_values(["unique_id", "ds"]).groupby(
            "unique_id", sort=True
        ):
            values = group["y"].to_numpy(dtype=np.float32)
            inputs.append(values[-max_context:])
            unique_ids.append(str(unique_id))
            train_nonnegative[str(unique_id)] = bool(np.nanmin(values) >= 0)

        forecast_output = model.forecast(horizon=horizon, inputs=inputs)
        point_forecast = (
            forecast_output[0] if isinstance(forecast_output, tuple) else forecast_output
        )
        point_forecast = np.asarray(point_forecast, dtype=float)
        if point_forecast.shape != (len(unique_ids), horizon):
            raise ValueError(
                "TimesFM returned unexpected forecast shape "
                f"{point_forecast.shape}; expected {(len(unique_ids), horizon)}."
            )
        quantile_forecast = None
        if levels:
            # Channel 0 is the mean, channels 1..9 are q0.1..q0.9 (channel 5 = point).
            raw_quantiles = np.asarray(forecast_output[1], dtype=float)
            if raw_quantiles.shape[:2] != (len(unique_ids), horizon):
                raise ValueError(
                    f"TimesFM returned unexpected quantile shape {raw_quantiles.shape}."
                )
            quantile_forecast = _monotone_quantiles(
                raw_quantiles[..., [_TIMESFM_QUANTILE_CHANNELS[level] for level in levels]]
            )

        rows = _point_and_quantile_rows(
            dataset_name=dataset_name,
            model_name=model_name,
            unique_ids=unique_ids,
            test_df=test_df,
            horizon=horizon,
            point_forecast=point_forecast,
            train_nonnegative=train_nonnegative,
            levels=levels,
            quantile_forecast=quantile_forecast,
        )

        return ModelRunResult(
            model=model_name,
            status="ok",
            forecasts=pd.DataFrame(rows),
            details={
                "estimator": "timesfm.TimesFM_2p5_200M_torch",
                "timesfm_version": _package_version("timesfm"),
                "model_id": model_id,
                "revision": revision,
                "max_context": max_context,
                "max_horizon": max_horizon,
                "forecast_config": _timesfm_forecast_config_kwargs(
                    max_context=max_context,
                    max_horizon=max_horizon,
                    overrides=forecast_config_overrides,
                ),
                **_quantile_details(levels),
            },
        )
    except Exception as exc:
        return _failed_result(model_name, exc, "TimesFM load/forecast failed.")


_STATSFORECAST_ESTIMATORS = ("AutoARIMA", "AutoETS", "AutoTheta", "SeasonalNaive")


def run_statsforecast_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dataset_name: str,
    *,
    model_name: str,
    estimator: str,
    horizon: int,
    seasonality: int,
    freq: str | int,
    n_jobs: int,
    max_train_length: int | None = None,
    model_kwargs: dict[str, Any] | None = None,
) -> ModelRunResult:
    try:
        import statsforecast
        from statsforecast import StatsForecast
        from statsforecast import models as sf_models
    except Exception as exc:
        return _failed_result(model_name, exc, "StatsForecast import failed.")

    try:
        if estimator not in _STATSFORECAST_ESTIMATORS:
            raise ValueError(
                f"Unsupported statsforecast estimator {estimator!r}; "
                f"expected one of {_STATSFORECAST_ESTIMATORS}."
            )
        estimator_kwargs = {"season_length": seasonality}
        estimator_kwargs.update(model_kwargs or {})
        model = getattr(sf_models, estimator)(**estimator_kwargs)
        sf = StatsForecast(models=[model], freq=freq, n_jobs=n_jobs)
        train = train_df.loc[:, ["unique_id", "ds", "y"]].copy()
        train["unique_id"] = train["unique_id"].astype(str)
        if max_train_length is not None:
            train = (
                train.sort_values(["unique_id", "ds"], kind="mergesort")
                .groupby("unique_id", sort=True)
                .tail(int(max_train_length))
                .reset_index(drop=True)
            )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="statsforecast")
            forecast_df = sf.forecast(df=train, h=horizon)
        prediction_columns = [col for col in forecast_df.columns if col not in {"unique_id", "ds"}]
        if not prediction_columns:
            raise ValueError("StatsForecast returned no prediction column.")
        prediction_column = prediction_columns[0]

        test = test_df.sort_values(["unique_id", "ds"]).reset_index(drop=True).copy()
        forecast_df = forecast_df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
        if len(test) != len(forecast_df):
            raise ValueError(
                f"{estimator} returned {len(forecast_df)} rows; expected {len(test)} test rows."
            )
        if test["unique_id"].astype(str).tolist() != forecast_df["unique_id"].astype(str).tolist():
            raise ValueError(f"{estimator} forecast unique_id order does not match test order.")

        y_pred = forecast_df[prediction_column].to_numpy(dtype=float)
        train_nonnegative = (
            train_df.groupby("unique_id", sort=True)["y"].min().astype(float).ge(0.0).to_dict()
        )
        rows: list[dict[str, object]] = []
        for row, pred in zip(test.to_dict("records"), y_pred, strict=True):
            unique_id = str(row["unique_id"])
            y_hat = float(pred)
            if train_nonnegative.get(unique_id, False):
                y_hat = max(0.0, y_hat)
            rows.append(
                {
                    "dataset": dataset_name,
                    "model": model_name,
                    "unique_id": unique_id,
                    "horizon": int(row.get("horizon", 0)) if "horizon" in row else None,
                    "ds": row["ds"],
                    "y_true": float(row["y"]),
                    "y_pred": y_hat,
                }
            )

        forecasts = pd.DataFrame(rows)
        forecasts["horizon"] = forecasts.groupby("unique_id").cumcount() + 1
        return ModelRunResult(
            model=model_name,
            status="ok",
            forecasts=forecasts.loc[
                :, ["dataset", "model", "unique_id", "horizon", "ds", "y_true", "y_pred"]
            ],
            details={
                "estimator": f"statsforecast.models.{estimator}",
                "statsforecast_version": getattr(statsforecast, "__version__", "unknown"),
                "season_length": seasonality,
                "freq": freq,
                "n_jobs": n_jobs,
                "max_train_length": max_train_length,
                "model_kwargs": estimator_kwargs,
            },
        )
    except Exception as exc:
        return _failed_result(model_name, exc, f"{estimator} fit/forecast failed.")


def _prophet_fit_predict_worker(
    payload: tuple[str, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]],
) -> tuple[str, np.ndarray]:
    """Fit Prophet on one series and predict the future timestamps.

    Top-level function with a plain-array payload so it pickles under the
    multiprocessing "spawn" start method.
    """
    unique_id, train_ds, train_y, future_ds, prophet_kwargs = payload

    import logging

    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)

    import pandas as pd
    from prophet import Prophet

    model_kwargs = {"uncertainty_samples": 0}
    model_kwargs.update(prophet_kwargs)
    model = Prophet(**model_kwargs)
    model.fit(pd.DataFrame({"ds": pd.to_datetime(train_ds), "y": train_y}))
    prediction = model.predict(pd.DataFrame({"ds": pd.to_datetime(future_ds)}))
    return unique_id, prediction["yhat"].to_numpy(dtype=float)


def run_prophet(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dataset_name: str,
    *,
    horizon: int,
    time_freq: str,
    model_name: str = "prophet",
    max_train_length: int | None = 4320,
    n_jobs: int = 1,
    model_kwargs: dict[str, Any] | None = None,
) -> ModelRunResult:
    try:
        import prophet
    except Exception as exc:
        return _failed_result(model_name, exc, "Prophet import failed.")

    try:
        from timestransfer.data import ensure_datetime_ds

        train_dt, test_dt = ensure_datetime_ds(train_df, test_df, time_freq=time_freq)

        test_dt_groups = {
            str(unique_id): group.sort_values("ds")
            for unique_id, group in test_dt.groupby("unique_id", sort=True)
        }
        payloads: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = []
        train_nonnegative: dict[str, bool] = {}
        sorted_train = train_dt.sort_values(["unique_id", "ds"], kind="mergesort")
        for unique_id, group in sorted_train.groupby("unique_id", sort=True):
            unique_id = str(unique_id)
            if max_train_length is not None:
                group = group.tail(int(max_train_length))
            values = group["y"].to_numpy(dtype=float)
            train_nonnegative[unique_id] = bool(np.nanmin(values) >= 0.0)
            payloads.append(
                (
                    unique_id,
                    group["ds"].to_numpy(),
                    values,
                    test_dt_groups[unique_id]["ds"].to_numpy(),
                    dict(model_kwargs or {}),
                )
            )

        if n_jobs > 1:
            import multiprocessing

            with multiprocessing.get_context("spawn").Pool(processes=n_jobs) as pool:
                worker_results = pool.map(_prophet_fit_predict_worker, payloads)
        else:
            worker_results = [_prophet_fit_predict_worker(payload) for payload in payloads]

        predictions = {unique_id: yhat for unique_id, yhat in worker_results}

        rows: list[dict[str, object]] = []
        test_groups = {
            str(unique_id): group.sort_values("ds").reset_index(drop=True)
            for unique_id, group in test_df.groupby("unique_id", sort=True)
        }
        for unique_id, test_group in test_groups.items():
            yhat = predictions[unique_id]
            if len(yhat) != horizon:
                raise ValueError(
                    f"Prophet returned {len(yhat)} predictions for series {unique_id!r}; "
                    f"expected {horizon}."
                )
            for h in range(1, horizon + 1):
                y_pred = float(yhat[h - 1])
                if train_nonnegative[unique_id]:
                    y_pred = max(0.0, y_pred)
                test_row = test_group.iloc[h - 1]
                rows.append(
                    {
                        "dataset": dataset_name,
                        "model": model_name,
                        "unique_id": unique_id,
                        "horizon": h,
                        "ds": test_row["ds"],
                        "y_true": float(test_row["y"]),
                        "y_pred": y_pred,
                    }
                )

        return ModelRunResult(
            model=model_name,
            status="ok",
            forecasts=pd.DataFrame(rows),
            details={
                "estimator": "prophet.Prophet",
                "prophet_version": getattr(prophet, "__version__", "unknown"),
                "time_freq": time_freq,
                "max_train_length": max_train_length,
                "n_jobs": n_jobs,
                "uncertainty_samples": 0,
                "model_kwargs": dict(model_kwargs or {}),
            },
        )
    except Exception as exc:
        return _failed_result(model_name, exc, "Prophet fit/forecast failed.")


def run_chronos2(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dataset_name: str,
    *,
    horizon: int,
    model_name: str = "chronos2",
    model_id: str = "amazon/chronos-2",
    revision: str | None = None,
    context_length: int = 8192,
    batch_size: int = 100,
    device_map: str = "cuda",
    quantile_levels: Sequence[float] | None = None,
) -> ModelRunResult:
    """Univariate Chronos-2 median forecasts; cross-learning is off so series stay independent.

    ``quantile_levels`` adds one column per level; levels Chronos-2 was not trained on are
    interpolated by the pipeline. The median is read from the same output either way.
    """
    try:
        from chronos import BaseChronosPipeline
    except Exception as exc:
        return _failed_result(model_name, exc, "Chronos import failed.")

    try:
        import torch

        cache_key = f"{model_id}@{revision}@{device_map}"
        if cache_key not in _CHRONOS_PIPELINE_CACHE:
            _CHRONOS_PIPELINE_CACHE[cache_key] = BaseChronosPipeline.from_pretrained(
                model_id, revision=revision, device_map=device_map
            )
        pipeline = _CHRONOS_PIPELINE_CACHE[cache_key]
        if type(pipeline).__name__ != "Chronos2Pipeline":
            raise TypeError(
                f"{model_id!r} loaded as {type(pipeline).__name__}, not Chronos2Pipeline."
            )

        contexts: list[Any] = []
        unique_ids: list[str] = []
        train_nonnegative: dict[str, bool] = {}
        sorted_train = train_df.sort_values(["unique_id", "ds"], kind="mergesort")
        for unique_id, group in sorted_train.groupby("unique_id", sort=True):
            values = group["y"].to_numpy(dtype=np.float32)
            contexts.append(torch.tensor(values[-context_length:]))
            unique_ids.append(str(unique_id))
            train_nonnegative[str(unique_id)] = bool(np.nanmin(values) >= 0.0)

        levels = _validate_quantile_levels(quantile_levels)
        requested_levels = sorted({0.5, *levels})
        quantiles, _ = pipeline.predict_quantiles(
            contexts,
            prediction_length=horizon,
            quantile_levels=requested_levels,
            batch_size=batch_size,
            context_length=context_length,
            cross_learning=False,
        )
        # One (n_variates=1, horizon, n_quantiles) tensor per series.
        all_quantiles = np.stack([q[0].to(torch.float32).cpu().numpy() for q in quantiles]).astype(
            float
        )
        point_forecast = all_quantiles[..., requested_levels.index(0.5)]
        if point_forecast.shape != (len(unique_ids), horizon):
            raise ValueError(
                "Chronos-2 returned unexpected forecast shape "
                f"{point_forecast.shape}; expected {(len(unique_ids), horizon)}."
            )
        quantile_forecast = None
        if levels:
            quantile_forecast = _monotone_quantiles(
                all_quantiles[..., [requested_levels.index(level) for level in levels]]
            )

        rows = _point_and_quantile_rows(
            dataset_name=dataset_name,
            model_name=model_name,
            unique_ids=unique_ids,
            test_df=test_df,
            horizon=horizon,
            point_forecast=point_forecast,
            train_nonnegative=train_nonnegative,
            levels=levels,
            quantile_forecast=quantile_forecast,
        )

        return ModelRunResult(
            model=model_name,
            status="ok",
            forecasts=pd.DataFrame(rows),
            details={
                "estimator": "chronos.Chronos2Pipeline",
                "chronos_version": _package_version("chronos-forecasting"),
                "model_id": model_id,
                "revision": revision,
                "context_length": context_length,
                "model_context_length": int(pipeline.model_context_length),
                "batch_size": batch_size,
                "cross_learning": False,
                "point_forecast": "median",
                **_quantile_details(levels),
            },
        )
    except Exception as exc:
        return _failed_result(model_name, exc, "Chronos-2 load/forecast failed.")


_TIMESFM_QUANTILE_CHANNELS = {round(0.1 * i, 1): i for i in range(1, 10)}


def _validate_quantile_levels(levels: Sequence[float] | None) -> list[float]:
    """Sorted, de-duplicated levels in (0, 1); empty when quantiles are disabled."""
    if not levels:
        return []
    cleaned = sorted({round(float(level), 6) for level in levels})
    if cleaned[0] <= 0.0 or cleaned[-1] >= 1.0:
        raise ValueError(f"Quantile levels must lie strictly in (0, 1); got {cleaned}.")
    return cleaned


def _monotone_quantiles(values: np.ndarray) -> np.ndarray:
    """Sort along the last (level) axis: the monotone rearrangement of crossed quantiles."""
    return np.sort(np.asarray(values, dtype=float), axis=-1)


def _quantile_fields(
    levels: list[float], values: np.ndarray | None, nonnegative: bool
) -> dict[str, float]:
    """Quantile columns for one forecast row, clipped at zero like the median."""
    if not levels:
        return {}
    if nonnegative:
        values = np.maximum(values, 0.0)
    return {
        quantile_column(level): float(value) for level, value in zip(levels, values, strict=True)
    }


def _quantile_details(levels: list[float]) -> dict[str, Any]:
    # Omitted when disabled so metadata of point-only runs is unchanged.
    return {"quantile_levels": levels} if levels else {}


def _point_and_quantile_rows(
    *,
    dataset_name: str,
    model_name: str,
    unique_ids: list[str],
    test_df: pd.DataFrame,
    horizon: int,
    point_forecast: np.ndarray,
    train_nonnegative: dict[str, bool],
    levels: list[float],
    quantile_forecast: np.ndarray | None,
) -> list[dict[str, object]]:
    """Long forecast rows from (n_series, horizon) medians and (n_series, horizon, n_levels)
    quantiles; series with nonnegative training history are clipped at zero."""
    rows: list[dict[str, object]] = []
    test_groups = {
        str(unique_id): group.sort_values("ds").reset_index(drop=True)
        for unique_id, group in test_df.groupby("unique_id", sort=True)
    }
    for series_idx, unique_id in enumerate(unique_ids):
        test_group = test_groups[unique_id]
        nonnegative = train_nonnegative[unique_id]
        for h in range(1, horizon + 1):
            y_pred = float(point_forecast[series_idx, h - 1])
            if nonnegative:
                y_pred = max(0.0, y_pred)
            test_row = test_group.iloc[h - 1]
            rows.append(
                {
                    "dataset": dataset_name,
                    "model": model_name,
                    "unique_id": unique_id,
                    "horizon": h,
                    "ds": test_row["ds"],
                    "y_true": float(test_row["y"]),
                    "y_pred": y_pred,
                    **_quantile_fields(
                        levels,
                        None if quantile_forecast is None else quantile_forecast[series_idx, h - 1],
                        nonnegative,
                    ),
                }
            )
    return rows


def _timesfm_forecast_config_kwargs(
    *,
    max_context: int,
    max_horizon: int,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    kwargs = {
        "max_context": max_context,
        "max_horizon": max_horizon,
        "normalize_inputs": True,
        "use_continuous_quantile_head": True,
        "force_flip_invariance": True,
        "infer_is_positive": True,
        "fix_quantile_crossing": True,
    }
    kwargs.update(overrides or {})
    return kwargs


def _make_timesfm_forecast_config(
    timesfm_module: Any,
    *,
    max_context: int,
    max_horizon: int,
    overrides: dict[str, Any] | None = None,
) -> Any:
    kwargs = _timesfm_forecast_config_kwargs(
        max_context=max_context,
        max_horizon=max_horizon,
        overrides=overrides,
    )
    # No fallback: silently dropping flags would make recorded metadata wrong.
    return timesfm_module.ForecastConfig(**kwargs)


def _forecast_frame(
    *,
    dataset_name: str,
    model: str,
    test_index: pd.DataFrame,
    y_pred_scaled: np.ndarray,
) -> pd.DataFrame:
    frame = test_index.loc[
        :, ["unique_id", "horizon", "ds", "y_true", "scale", "train_nonnegative"]
    ].copy()
    frame["dataset"] = dataset_name
    frame["model"] = model
    frame["y_pred"] = y_pred_scaled.astype(float) * frame["scale"].astype(float).to_numpy()
    nonnegative_mask = frame["train_nonnegative"].astype(bool)
    frame.loc[nonnegative_mask, "y_pred"] = frame.loc[nonnegative_mask, "y_pred"].clip(lower=0.0)
    return frame.loc[:, ["dataset", "model", "unique_id", "horizon", "ds", "y_true", "y_pred"]]


def _package_version(name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def _failed_result(model: str, exc: Exception, message: str) -> ModelRunResult:
    return ModelRunResult(
        model=model,
        status="failed",
        forecasts=None,
        details={
            "message": message,
            "error_type": type(exc).__name__,
            "error": str(exc),
        },
    )
