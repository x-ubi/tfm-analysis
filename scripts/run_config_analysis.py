"""Analyses of the context length study: TimesFM 2.5 inference configuration (context length, flip invariance).

Reads the configuration grid (configs/timesfm_config.yaml, outputs/timesfm_config) and the
post-hoc selection/combination runs of scripts/run_timesfm_config_selection.sh, and writes
CSV tables: per-task scores, their aggregates, Diebold-Mariano tests and bootstrap
intervals against the default (context 1024) and the longest context. All scores use the
rolling protocol's evaluated windows (min 3 past windows).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd

from timestransfer.combination import (
    build_combination_table,
    load_forecasts,
    load_mase_scales,
)
from timestransfer.combination_analysis import (
    aggregate_relative,
    bootstrap_aggregate,
    dm_tests,
    relative_to_baseline,
    task_mase,
    window_losses,
)
from timestransfer.metadata import _git_metadata

DEFAULT = "timesfm_2p5_ctx1024"
LONG = "timesfm_2p5_ctx16256"
COMBINERS = ["equal_mean", "median", "select_task", "select_series", "nnls_task"]
RUNS = [
    "tfm_ctx",
    "tfm_cfg",
    "chr_ctx",
    "default_pair",
    "long_pair",
    "all_cfg",
    "default_trio",
    "long_trio",
]
TESTED = [
    "timesfm_2p5_ctx8192",
    LONG,
    "timesfm_2p5_ctx16256_noflip",
    "tfm_ctx:select_task",
    "tfm_cfg:select_task",
    "tfm_cfg:nnls_task",
    "chronos2_ctx8192",
    "default_pair:nnls_task",
    "long_pair:nnls_task",
    "long_pair:select_task",
    "long_trio:nnls_task",
    "all_cfg:nnls_task",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", default="outputs/timesfm_config")
    parser.add_argument("--baseline", default="seasonal_naive")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    out = run_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    record: dict = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "args": vars(args)}

    scales = load_mase_scales([run_dir / "metrics/mase_scales.csv"])
    frames = []
    for run in RUNS:
        combined = load_forecasts([run_dir / "selection" / run / "forecasts/combined_forecasts.parquet"])
        is_combiner = combined["model"].isin(COMBINERS)
        combined.loc[is_combiner, "model"] = run + ":" + combined.loc[is_combiner, "model"]
        frames.append(combined)
    combined = pd.concat(frames, ignore_index=True).drop_duplicates(
        ["dataset", "model", "unique_id", "window", "horizon"]
    )
    models = sorted(combined["model"].unique())
    table = build_combination_table(combined, scales, models)
    record["n_rows"] = int(len(table.frame))

    relative = relative_to_baseline(task_mase(table), args.baseline)
    relative.to_csv(out / "task_scores.csv", index=False)
    aggregate_relative(relative).to_csv(out / "aggregate.csv", index=False)

    losses = window_losses(table)
    tests = dm_tests(losses, TESTED, [DEFAULT, LONG])
    tests.to_csv(out / "dm_tests.csv", index=False)

    bootstrap = pd.concat(
        [
            bootstrap_aggregate(
                table,
                args.baseline,
                [DEFAULT, LONG],
                n_boot=args.n_boot,
                seed=args.seed,
                resample=resample,
            ).assign(resample=resample)
            for resample in ("series", "windows", "both")
        ],
        ignore_index=True,
    )
    bootstrap.to_csv(out / "bootstrap.csv", index=False)

    record["git"] = _git_metadata()
    (out / "run.json").write_text(json.dumps(record, indent=2, default=str))
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
