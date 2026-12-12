import pytest

from timestransfer import runner as runner_module
from timestransfer.models import ModelRunResult
from timestransfer.runner import MODEL_RUNNERS, _dispatch_model


def test_registry_contains_expected_runners():
    expected = {
        "linear_regression",
        "tabpfn_ts",
        "timesfm_2p5",
        "auto_arima",
        "seasonal_naive",
        "auto_ets",
        "auto_theta",
        "chronos2",
    }
    assert expected <= set(MODEL_RUNNERS)


def test_dispatch_honors_runner_field_and_passes_entry_name(monkeypatch):
    seen = {}

    def fake_entry(model_name, model_cfg, ctx):
        seen["model_name"] = model_name
        seen["max_context"] = model_cfg.get("max_context")
        return ModelRunResult(model=model_name, status="ok", forecasts=None, details={})

    monkeypatch.setitem(runner_module.MODEL_RUNNERS, "fake_runner", fake_entry)

    result = _dispatch_model(
        "timesfm_2p5_ctx4096", {"runner": "fake_runner", "max_context": 4096}, ctx=None
    )

    assert result.model == "timesfm_2p5_ctx4096"
    assert seen == {"model_name": "timesfm_2p5_ctx4096", "max_context": 4096}


def test_dispatch_defaults_runner_to_entry_name(monkeypatch):
    def fake_entry(model_name, model_cfg, ctx):
        return ModelRunResult(model=model_name, status="ok", forecasts=None, details={})

    monkeypatch.setitem(runner_module.MODEL_RUNNERS, "some_model", fake_entry)

    result = _dispatch_model("some_model", {"enabled": True}, ctx=None)

    assert result.model == "some_model"


def test_dispatch_unknown_runner_raises():
    with pytest.raises(ValueError, match="Unknown model runner"):
        _dispatch_model("mystery", {}, ctx=None)


def test_statsforecast_entry_skips_season_length_above_limit():
    ctx = type("Ctx", (), {"seasonality": 96})()

    result = MODEL_RUNNERS["auto_arima"]("auto_arima", {"max_season_length": 52}, ctx)

    assert result.status == "skipped"
    assert "96" in result.details["message"]


def test_foundation_model_entries_pass_quantiles_and_batch_size(monkeypatch):
    seen = {}

    def fake_runner(name):
        def _run(*args, **kwargs):
            seen[name] = kwargs
            return ModelRunResult(
                model=kwargs["model_name"], status="ok", forecasts=None, details={}
            )

        return _run

    for name in ("run_timesfm_2p5", "run_chronos2", "run_tabpfn_ts"):
        monkeypatch.setattr(runner_module, name, fake_runner(name))
    split = type("Split", (), {"train": None, "test": None})()
    ctx = type(
        "Ctx",
        (),
        {"split": split, "dataset_name": "toy", "horizon": 2, "freq": "h", "dataset_config": {}},
    )()
    cfg = {"quantile_levels": [0.1, 0.9], "per_core_batch_size": 64, "normalize_inputs": True}

    MODEL_RUNNERS["timesfm_2p5"]("timesfm_2p5", cfg, ctx)
    MODEL_RUNNERS["chronos2"]("chronos2", {"quantile_levels": [0.1, 0.9]}, ctx)
    MODEL_RUNNERS["tabpfn_ts"]("tabpfn_ts", {}, ctx)

    assert seen["run_timesfm_2p5"]["quantile_levels"] == [0.1, 0.9]
    assert seen["run_timesfm_2p5"]["forecast_config_overrides"] == {
        "normalize_inputs": True,
        "per_core_batch_size": 64,
    }
    assert seen["run_chronos2"]["quantile_levels"] == [0.1, 0.9]
    assert seen["run_tabpfn_ts"]["quantile_levels"] is None


def test_difference_then_integrate_recovers_a_perfect_forecast():
    import numpy as np
    import pandas as pd

    from timestransfer.runner import difference_train, integrate_forecasts

    t = np.arange(60, dtype=float)
    y = 10 + 0.5 * t + 3 * np.sin(2 * np.pi * t / 6)
    full = pd.DataFrame({"unique_id": "a", "ds": pd.date_range("2020", periods=60, freq="h"), "y": y})
    train, horizon = full.iloc[:48], 12
    for lag in (1, 6):
        diffed = difference_train(train, lag)
        assert len(diffed) == len(train) - lag
        # A perfect forecast of the differences must integrate back to the true future.
        true_diffs = np.diff(y, n=1) if lag == 1 else y[lag:] - y[:-lag]
        d_hat = true_diffs[48 - lag : 48 - lag + horizon]
        forecasts = pd.DataFrame(
            {"unique_id": "a", "horizon": np.arange(1, horizon + 1), "y_pred": d_hat, "q50": 0.0}
        )
        out = integrate_forecasts(forecasts, train, lag)
        np.testing.assert_allclose(out["y_pred"], y[48 : 48 + horizon])
        assert "q50" not in out.columns


def test_integrate_clips_nonnegative_series():
    import pandas as pd

    from timestransfer.runner import integrate_forecasts

    train = pd.DataFrame({"unique_id": "a", "ds": range(5), "y": [5.0, 4.0, 3.0, 2.0, 1.0]})
    forecasts = pd.DataFrame({"unique_id": "a", "horizon": [1, 2, 3], "y_pred": [-1.0, -1.0, -1.0]})
    assert integrate_forecasts(forecasts, train, 1)["y_pred"].tolist() == [0.0, 0.0, 0.0]


def test_dispatch_with_difference_lag_strips_the_key_and_integrates(monkeypatch):
    import pandas as pd

    from timestransfer.data import DatasetSplit
    from timestransfer.runner import DatasetRunContext

    seen = {}

    def fake_entry(model_name, model_cfg, ctx):
        seen["cfg"] = dict(model_cfg)
        seen["train_y"] = ctx.split.train["y"].tolist()
        frame = pd.DataFrame({"unique_id": "a", "horizon": [1, 2], "y_pred": [1.0, 1.0]})
        return ModelRunResult(model=model_name, status="ok", forecasts=frame, details={})

    monkeypatch.setitem(runner_module.MODEL_RUNNERS, "fake_runner", fake_entry)
    train = pd.DataFrame({"unique_id": "a", "ds": range(4), "y": [1.0, 3.0, 6.0, 10.0]})
    ctx = DatasetRunContext("d", {}, 2, 2, 1, DatasetSplit(train, train.iloc[:0]), None, 0)
    result = _dispatch_model("m", {"runner": "fake_runner", "difference_lag": 1}, ctx)
    assert "difference_lag" not in seen["cfg"]
    assert seen["train_y"] == [2.0, 3.0, 4.0]
    assert result.forecasts["y_pred"].tolist() == [11.0, 12.0]
    assert result.details["difference_lag"] == 1
