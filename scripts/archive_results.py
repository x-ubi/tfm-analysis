"""Copy the run outputs from the git-ignored ``outputs/`` tree into the tracked ``results/``
tree, or restore them from there.

Forecast parquets are split per (dataset, model) and recompressed with zstd so that no
file comes near GitHub's 100 MB limit; ``restore`` concatenates them back into
``outputs/<run>/forecasts/all_datasets_all_models.parquet`` and also writes them as the
per-(dataset, model) files ``outputs/<run>/forecasts/<dataset>_<model>.parquet`` that the
forecasting runs write, which some analyses read. Only the files listed below are kept:
the inputs of the analyses that the forecasting runs produce, and the tables of results.

    uv run python scripts/archive_results.py archive
    uv run python scripts/archive_results.py archive-finetune
    uv run python scripts/archive_results.py restore

Runs in ``POINT_ONLY`` are archived without quantile columns. ``restore`` skips files
that already exist in ``outputs/``.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
RESULTS = ROOT / "results"
FORECASTS = "forecasts/all_datasets_all_models.parquet"

# Output directories (relative to outputs/) whose forecasts are kept, with the metric and
# metadata files kept for each. "." is the main 5-window benchmark.
RUNS = {
    ".": [
        "metrics/metrics.csv",
        "metrics/mase_scales.csv",
        "metrics/relative_to_seasonal_naive.csv",
        "metrics/aggregate_relative_scores.csv",
        "metrics/window_spread.csv",
        "metadata/environment.json",
    ],
    "timesfm_tuning": [
        "metrics/metrics.csv",
        "metrics/mase_scales.csv",
        "metadata/environment.json",
    ],
    "combination": ["metrics/mase_scales.csv"],
    "combination_stats": [],
    "timesfm_config": ["metrics/metrics.csv", "metrics/mase_scales.csv"],
    "differencing": [],
}

# Runs archived without the q10..q90 columns (point forecasts and targets only), to keep
# the repository small; their quantiles exist only in outputs/.
POINT_ONLY = {"timesfm_config"}
QUANTILES = [f"q{i}0" for i in range(1, 10)]

# Tables of the analyses (relative to outputs/), stored under results/extras/.
EXTRAS = [
    *(
        f"analysis/{name}.csv"
        for name in (
            "series_features",
            "series_features_with_metrics",
            "feature_metric_correlations",
        )
    ),
    *(
        f"combination/analysis/{name}.csv"
        for name in (
            "aggregate",
            "regret_summary",
            "dm_tests",
            "dm_summary",
            "bootstrap",
            "shared_error",
            "combination_bound",
            "pairwise_theory",
            "winner_persistence",
            "learning_curves",
            "residual_summary",
            "residual_correlations",
        )
    ),
    *(
        f"timesfm_config/analysis/{name}.csv"
        for name in ("task_scores", "aggregate", "dm_tests", "bootstrap")
    ),
]


def _run_dir(base: Path, run: str) -> Path:
    return base if run == "." else base / run


def _results_run_dir(run: str) -> Path:
    return RESULTS / ("benchmark" if run == "." else run)


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".*"))
    else:
        shutil.copy2(source, target)


def archive(runs: list[str]) -> None:
    for run in runs:
        source = _run_dir(OUTPUTS, run)
        target = _results_run_dir(run)
        table = pq.read_table(source / FORECASTS)
        if run in POINT_ONLY:
            table = table.drop_columns([c for c in QUANTILES if c in table.column_names])
        split_dir = target / "forecasts"
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True)
        for dataset in sorted(pc.unique(table["dataset"]).to_pylist()):
            in_dataset = table.filter(pc.equal(table["dataset"], dataset))
            for model in sorted(pc.unique(in_dataset["model"]).to_pylist()):
                part = in_dataset.filter(pc.equal(in_dataset["model"], model))
                pq.write_table(
                    part,
                    split_dir / f"{dataset}__{model}.parquet",
                    compression="zstd",
                    compression_level=19,
                )
        _verify(table, split_dir)
        for item in RUNS[run]:
            _copy(source / item, target / item)
        print(f"archived {source} -> {target} ({table.num_rows} forecast rows)")
    for extra in EXTRAS:
        _copy(OUTPUTS / extra, RESULTS / "extras" / extra)


def _read_split(split_dir: Path) -> pa.Table:
    parts = [pq.read_table(path) for path in sorted(split_dir.glob("*.parquet"))]
    return pa.concat_tables(parts)


def _verify(original: pa.Table, split_dir: Path) -> None:
    keys = [
        ("dataset", "ascending"),
        ("model", "ascending"),
        ("unique_id", "ascending"),
        ("window", "ascending"),
        ("horizon", "ascending"),
    ]
    restored = _read_split(split_dir).select(original.column_names)
    if not restored.sort_by(keys).equals(original.sort_by(keys)):
        raise RuntimeError(f"Round trip of {split_dir} does not reproduce the forecasts.")


def restore(runs: list[str]) -> None:
    for run in runs:
        source = _results_run_dir(run)
        target = _run_dir(OUTPUTS, run)
        if (target / FORECASTS).exists():
            # Never replace a full local table (e.g. with quantiles) by a point-only archive.
            print(f"skipped {target / FORECASTS}: already exists")
            continue
        (target / "forecasts").mkdir(parents=True, exist_ok=True)
        pq.write_table(_read_split(source / "forecasts"), target / FORECASTS)
        for part in sorted((source / "forecasts").glob("*.parquet")):
            dataset, model = part.stem.split("__")
            shutil.copy2(part, target / "forecasts" / f"{dataset}_{model}.parquet")
        for item in RUNS[run]:
            _copy(source / item, target / item)
        print(f"restored {source} -> {target}")
    for extra in EXTRAS:
        _copy_new(RESULTS / "extras" / extra, OUTPUTS / extra)


def _copy_new(source: Path, target: Path) -> None:
    if target.exists():
        print(f"skipped {target}: already exists")
    else:
        _copy(source, target)


# Fine-tuning runs (outputs/finetune/...) and the joint comparison: per-task forecast
# files are stored point-only with zstd; adapters, run records and tables are copied as
# they are.
FINETUNE_FORECASTS = [
    "finetune/timesfm_lora_v2/forecasts",
    "finetune/timesfm_lora_seed1/forecasts",
    "finetune/timesfm_lora_seed2/forecasts",
    "finetune/chronos2_lora_c2048/forecasts",
]
CHRONOS_TASKS = [
    "ecl_h48",
    "ett_h1_h48",
    "ett_h1_h96",
    "ett_h2_h48",
    "ett_m1_h48",
    "ett_m2_h48",
    "exchange_h48",
    "ili_h48",
    "m4_hourly",
    "traffic_h48",
    "weather_h48",
]
STRATEGY_TABLES = [
    "aggregate",
    "task_scores",
    "regret_summary",
    "dm_tests",
    "bootstrap",
    "headline_tests",
    "gain_contrasts",
    "diversity",
    "accuracy_cost",
    "break_even",
]
FINETUNE_COPIES = [
    # TimesFM adapters of seed 0, used by finetune/measure_inference.py (the training of
    # TimesFM is bit-reproducible for a given seed, so those of seeds 1 and 2 are not kept)
    "finetune/timesfm_lora_v2/adapters",
    "finetune/timesfm_lora_v2/run_20261027T074055Z.json",
    "finetune/timesfm_lora_seed1/run_20261027T164726Z.json",
    "finetune/timesfm_lora_seed2/run_20261027T183043Z.json",
    "finetune/chronos2_lora_c2048/run_20261027T150414Z.json",
    # Chronos-2 adapters (its fine-tuning is not bit-reproducible)
    *(f"finetune/chronos2_lora_c2048/trainer/{task}/finetuned-ckpt" for task in CHRONOS_TASKS),
    # run records of the preliminary choice of the TimesFM learning rate
    "finetune/pilot/timesfm_lora/run_20261027T012605Z.json",
    "finetune/pilot/ettm1_lr1e-5/run_20261027T013233Z.json",
    "finetune/pilot/ettm1_lr3e-5/run_20261027T013812Z.json",
    "finetune/pilot/traffic_lr1e-4/run_20261027T014845Z.json",
    "finetune/pilot/traffic_lr1e-5/run_20261027T015919Z.json",
    # joint comparison; timings.csv is written by finetune/measure_inference.py
    *(f"strategy_comparison/{name}.csv" for name in STRATEGY_TABLES),
    "strategy_comparison/run.json",
    "strategy_comparison/timings.csv",
    "strategy_comparison/weight_stability/summary.csv",
    "strategy_comparison/weight_stability/window_gains.csv",
    # joint comparison without the tasks in the pretraining data of TimesFM 2.5
    *(
        f"strategy_comparison_no_overlap/{name}.csv"
        for name in ("aggregate", "bootstrap", "headline_tests", "gain_contrasts")
    ),
    # scripts/check_pretraining_overlap.py
    *(
        f"pretraining_overlap/{name}"
        for name in (
            "summary.json",
            "collection_folders.csv",
            "ili_series.csv",
            "traffic_windows.csv",
        )
    ),
]


def archive_finetune() -> None:
    for folder in FINETUNE_FORECASTS:
        target = RESULTS / folder
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        for path in sorted((OUTPUTS / folder).glob("*.parquet")):
            table = pq.read_table(path)
            table = table.drop_columns([c for c in QUANTILES if c in table.column_names])
            pq.write_table(table, target / path.name, compression="zstd", compression_level=19)
            if not pq.read_table(target / path.name).equals(table):
                raise RuntimeError(f"Round trip of {target / path.name} failed.")
    for item in FINETUNE_COPIES:
        _copy(OUTPUTS / item, RESULTS / item)
    print(f"archived fine-tuning outputs -> {RESULTS / 'finetune'}")


def restore_finetune() -> None:
    """Copy the fine-tuning and joint-comparison outputs back; existing targets are kept."""
    for item in FINETUNE_FORECASTS + FINETUNE_COPIES:
        _copy_new(RESULTS / item, OUTPUTS / item)
    print(f"restored fine-tuning and comparison outputs -> {OUTPUTS}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["archive", "restore", "archive-finetune"])
    parser.add_argument("--runs", nargs="+", choices=list(RUNS), default=list(RUNS))
    args = parser.parse_args()
    if args.action == "archive-finetune":
        archive_finetune()
    elif args.action == "archive":
        archive(args.runs)
    else:
        restore(args.runs)
        restore_finetune()


if __name__ == "__main__":
    main()
