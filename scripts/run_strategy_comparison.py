"""Joint comparison: combination vs configuration vs fine-tuning on one common evaluation set.

Collects zero-shot forecasts (configuration grid, TabPFN-TS from the combination run) and
fine-tuned forecasts (finetune/train_lora.py, finetune/chronos2_ft.py), renames them to
short strategy names, and drops each task's 3 oldest windows: they are the fine-tuning
validation (early-stopping) windows, so forecasts there are not out of sample. Combiners
are refitted under the rolling protocol on the remaining windows only, which leaves the
windows 0..K-7 as the common evaluation set for every strategy (14 windows, 4 for M4 and
ILI).

Writes to --outputs-dir: per-task scores and aggregates, bootstrap intervals (five
resampling schemes, including moving blocks of windows), bootstrap intervals of
combination gains and their differences, Holm-adjusted bootstrap tests of the headline
contrasts (HEADLINE_FAMILY, headline_tests.csv), DM tests, the maximum regret, the diversity
of each candidate member relative to TimesFM, an accuracy-cost table (one-time training vs
recurring inference GPU time) and the break-even number of forecast origins.

    uv run python scripts/run_strategy_comparison.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from timestransfer.combination import (
    AnchoredWeights,
    FORECAST_COLUMNS,
    CombinationTable,
    EqualMean,
    LinearCombiner,
    RollingProtocol,
    build_combination_table,
    load_mase_scales,
    nnls_weights,
    rolling_combine,
    select_best,
)
from timestransfer.combination_analysis import (
    RESAMPLE_SCHEMES,
    aggregate_relative,
    anchor_pair_theory,
    bootstrap_aggregate,
    bootstrap_contrasts,
    bootstrap_replicates,
    dm_tests,
    holm_adjust,
    regret_summary,
    regret_table,
    relative_to_baseline,
    task_mase,
    window_losses,
)
from timestransfer.metadata import _git_metadata

GRID = "outputs/timesfm_config/forecasts/all_datasets_all_models.parquet"
GRID_ALIASES = {
    "seasonal_naive": "seasonal_naive",
    "timesfm_2p5_ctx1024": "tfm_default",
    "timesfm_2p5_ctx8192": "tfm_ctx8192",
    "timesfm_2p5_ctx16256": "tfm_long",
    **{f"timesfm_2p5_ctx{c}": f"tfm_ctx{c}" for c in (512, 2048, 4096)},
    "chronos2_ctx8192": "chr_default",
    "chronos2_ctx2048": "chr_ctx2048",
}
CONTEXT_POOL = ["tfm_ctx512", "tfm_default", "tfm_ctx2048", "tfm_ctx4096", "tfm_ctx8192", "tfm_long"]
# (glob, {source model: alias})
SOURCES = [
    ("outputs/combination/forecasts/*_tabpfn_ts.parquet", {"tabpfn_ts": "tabpfn"}),
    (
        "outputs/finetune/timesfm_lora_v2/forecasts/*.parquet",
        {"timesfm_2p5_lora": "tfm_lora", "timesfm_2p5_lora_inf16256": "tfm_lora_long"},
    ),
    *[
        (
            f"outputs/finetune/timesfm_lora_seed{s}/forecasts/*.parquet",
            {
                f"timesfm_2p5_lora_s{s}": f"tfm_lora_s{s}",
                f"timesfm_2p5_lora_s{s}_inf16256": f"tfm_lora_long_s{s}",
            },
        )
        for s in (1, 2)
    ],
    (
        "outputs/finetune/chronos2_lora_c2048/forecasts/*.parquet",
        {"chronos2_lora": "chr_lora_c2048", "chronos2_lora_inf8192": "chr_lora_long"},
    ),
    (
        "outputs/combination_stats/forecasts/all_datasets_all_models.parquet",
        {"auto_ets": "ets", "auto_theta": "theta"},
    ),
    (
        "outputs/differencing/forecasts/all_datasets_all_models.parquet",
        {
            "timesfm_2p5_ctx1024_diff1": "tfm_diff1",
            "timesfm_2p5_ctx1024_sdiff": "tfm_sdiff",
            "timesfm_2p5_ctx16256_diff1": "tfm_long_diff1",
            "timesfm_2p5_ctx16256_sdiff": "tfm_long_sdiff",
            "chronos2_ctx8192_diff1": "chr_diff1",
            "chronos2_ctx8192_sdiff": "chr_sdiff",
        },
    ),
]
POOLS = {
    "default_pair": ["tfm_default", "chr_default"],
    "cheap_pair": ["tfm_default", "chr_ctx2048"],
    "default_trio": ["tfm_default", "chr_default", "tabpfn"],
    "long_pair": ["tfm_long", "chr_default"],
    "long_trio": ["tfm_long", "chr_default", "tabpfn"],
    "lora_long_pair": ["tfm_lora_long", "chr_default"],
    "lora_long_trio": ["tfm_lora_long", "chr_default", "tabpfn"],
    "both_ft_pair": ["tfm_lora_long", "chr_lora_long"],
    # H2: complex + simple. The TimesFM member comes first (anchor of nnls_anchor50).
    "default_stats": ["tfm_default", "ets", "theta"],
    "default_chr_stats": ["tfm_default", "chr_default", "ets", "theta"],
    "long_stats": ["tfm_long", "ets", "theta"],
    "long_chr_stats": ["tfm_long", "chr_default", "ets", "theta"],
    "lora_long_stats": ["tfm_lora_long", "ets", "theta"],
    "lora_long_chr_stats": ["tfm_lora_long", "chr_default", "ets", "theta"],
    # H3: the same model on differenced inputs.
    "default_diff": ["tfm_default", "tfm_diff1", "tfm_sdiff"],
    "long_diff": ["tfm_long", "tfm_long_diff1", "tfm_long_sdiff"],
    "long_chr_diff": ["tfm_long", "chr_default", "tfm_long_diff1", "tfm_long_sdiff"],
    # The differenced views stay zero-shot TimesFM at ctx 16256 (no LoRA-differenced runs).
    "lora_long_diff": ["tfm_lora_long", "tfm_long_diff1", "tfm_long_sdiff"],
    "lora_long_chr_diff": ["tfm_lora_long", "chr_default", "tfm_long_diff1", "tfm_long_sdiff"],
}
# Candidates placed on the diversity-accuracy plane relative to each anchor.
DIVERSITY_ANCHORS = ["tfm_default", "tfm_long"]
SELECTION_POOLS = {"ctx_select": CONTEXT_POOL}
PRIMARY = "nnls_task"
REFERENCES = ["tfm_default", "tfm_long"]
# Combination gain = combination / its TimesFM member; contrasts compare the gains.
GAINS = {
    "gain_default": ("default_pair", "tfm_default"),
    "gain_long": ("long_pair", "tfm_long"),
    "gain_lora_long": ("lora_long_pair", "tfm_lora_long"),
    "gain_both_ft": ("both_ft_pair", "tfm_lora_long"),
}
GAIN_DIFFERENCES = {
    "gain_long_vs_default": ("gain_long", "gain_default"),
    "gain_lora_long_vs_long": ("gain_lora_long", "gain_long"),
    "gain_lora_long_vs_default": ("gain_lora_long", "gain_default"),
    "gain_both_ft_vs_lora_long": ("gain_both_ft", "gain_lora_long"),
}
# Adding TabPFN-TS to a TimesFM + Chronos-2 pair: trio / pair (below 1: TabPFN-TS helps).
TABPFN_ADDED = {
    "tabpfn_added_default": ("default_trio", "default_pair"),
    "tabpfn_added_long": ("long_trio", "long_pair"),
    "tabpfn_added_lora_long": ("lora_long_trio", "lora_long_pair"),
}
# Adding statistical or differenced members, with the anchored combiner on both sides:
# extended pool / base (below 1: the added members help).
ANCHORED = "nnls_anchor50"
MEMBERS_ADDED = {
    "stats_added_default": (f"default_stats:{ANCHORED}", "tfm_default"),
    "stats_added_long": (f"long_stats:{ANCHORED}", "tfm_long"),
    "stats_added_lora_long": (f"lora_long_stats:{ANCHORED}", "tfm_lora_long"),
    "stats_added_default_pair": (f"default_chr_stats:{ANCHORED}", f"default_pair:{ANCHORED}"),
    "stats_added_long_pair": (f"long_chr_stats:{ANCHORED}", f"long_pair:{ANCHORED}"),
    "stats_added_lora_long_pair": (
        f"lora_long_chr_stats:{ANCHORED}", f"lora_long_pair:{ANCHORED}"
    ),
    "diff_added_default": (f"default_diff:{ANCHORED}", "tfm_default"),
    "diff_added_long": (f"long_diff:{ANCHORED}", "tfm_long"),
    "diff_added_long_pair": (f"long_chr_diff:{ANCHORED}", f"long_pair:{ANCHORED}"),
    "diff_added_lora_long": (f"lora_long_diff:{ANCHORED}", "tfm_lora_long"),
    "diff_added_lora_long_pair": (f"lora_long_chr_diff:{ANCHORED}", f"lora_long_pair:{ANCHORED}"),
}
# Single-strategy ratios a / b, reported with the contrasts (below 1: a is better).
RATIOS = {
    "long_vs_default": ("tfm_long", "tfm_default"),
    "lora_long_vs_long": ("tfm_lora_long", "tfm_long"),
    "lora_vs_default": ("tfm_lora", "tfm_default"),
    "chr_lora_vs_chr": ("chr_lora_long", "chr_default"),  # both forecasting at ctx 8192
    "chr_lora_c2048_vs_chr_c2048": ("chr_lora_c2048", "chr_ctx2048"),
}
# Fine-tuning effect averaged over the training seeds: geometric mean of the seeds' aggregates
# divided by the zero-shot model at the same inference context.
SEED_MEANS = {
    "lora_seedmean_vs_default": (["tfm_lora", "tfm_lora_s1", "tfm_lora_s2"], "tfm_default"),
    "lora_long_seedmean_vs_long": (
        ["tfm_lora_long", "tfm_lora_long_s1", "tfm_lora_long_s2"], "tfm_long"
    ),
}
# H1: weights against choosing one model per task, both fitted on the same earlier windows
# (below 1: combining beats the attainable form of "use the best single model").
COMBINATION_VS_SELECTION = {
    f"combination_vs_selection_{pool}": (f"{pool}:{PRIMARY}", f"{pool}:select_task")
    for pool in ("default_pair", "default_trio", "long_pair", "long_trio")
}
# Headline aggregate contrasts tested as one family: the bootstrap p-values (two-sided,
# H0: contrast = 1) are Holm-adjusted across the family within each resampling scheme.
# The intervals in gain_contrasts.csv stay per-contrast and unadjusted.
HEADLINE_FAMILY = {
    "long_vs_default": "TimesFM: ctx 16256 vs ctx 1024",
    "lora_vs_default": "TimesFM: LoRA vs zero-shot at ctx 1024",
    "lora_long_vs_long": "TimesFM: LoRA vs zero-shot at ctx 16256",
    "gain_default": "Chronos-2 added (NNLS) to TimesFM ctx 1024",
    "gain_long": "Chronos-2 added (NNLS) to TimesFM ctx 16256",
    "gain_lora_long": "Chronos-2 added (NNLS) to TimesFM LoRA@16256",
    "stats_added_default": "AutoETS + AutoTheta added (anchored) to TimesFM ctx 1024",
    "stats_added_long": "AutoETS + AutoTheta added (anchored) to TimesFM ctx 16256",
    "diff_added_default": "Differenced views added (anchored) to TimesFM ctx 1024",
    "diff_added_long": "Differenced views added (anchored) to TimesFM ctx 16256",
    "diff_added_lora_long": "Differenced views added (anchored) to TimesFM LoRA@16256",
    "diff_added_long_pair": "Differenced views added (anchored) to TimesFM 16256 + Chronos-2",
    "tabpfn_added_long": "TabPFN-TS added (NNLS) to TimesFM 16256 + Chronos-2",
}
# Fine-tuned strategy -> (training run records, the run's model name for its inference time)
TRAINING_RUNS = {
    "tfm_lora": ("outputs/finetune/timesfm_lora_v2/run_*.json", "timesfm_2p5_lora"),
    "tfm_lora_long": ("outputs/finetune/timesfm_lora_v2/run_*.json", "timesfm_2p5_lora_inf16256"),
    "chr_lora_c2048": ("outputs/finetune/chronos2_lora_c2048/run_*.json", "chronos2_lora"),
    "chr_lora_long": ("outputs/finetune/chronos2_lora_c2048/run_*.json", "chronos2_lora_inf8192"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mase-scales", default="outputs/timesfm_config/metrics/mase_scales.csv")
    parser.add_argument("--outputs-dir", default="outputs/strategy_comparison")
    parser.add_argument("--baseline", default="seasonal_naive")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--block-length", type=int, default=3)
    parser.add_argument(
        "--timings",
        default="outputs/strategy_comparison/timings.csv",
        help="CSV (strategy, dataset, seconds_per_window) of measured inference times, written "
        "by finetune/measure_inference.py. Training times come from the run records of "
        "fine-tuning.",
    )
    parser.add_argument(
        "--exclude-datasets",
        nargs="*",
        default=[],
        help="Tasks left out of the comparison, e.g. a robustness check without the tasks "
        "that overlap with TimesFM's pretraining data.",
    )
    return parser.parse_args()


# --- data


def _read(paths: list[str], aliases: dict[str, str]) -> pd.DataFrame:
    frames = [
        pd.read_parquet(path, columns=FORECAST_COLUMNS, filters=[("model", "in", list(aliases))])
        for path in paths
    ]
    frame = pd.concat(frames, ignore_index=True)
    frame["model"] = frame["model"].map(aliases)
    frame["unique_id"] = frame["unique_id"].astype(str)
    frame["ds"] = frame["ds"].astype(str)
    return frame


def load_strategies() -> pd.DataFrame:
    frames = [_read([GRID], GRID_ALIASES)]
    for pattern, aliases in SOURCES:
        paths = sorted(glob.glob(pattern))
        if not paths:
            raise SystemExit(f"No forecasts match {pattern}")
        frames.append(_read(paths, aliases))
    forecasts = pd.concat(frames, ignore_index=True)
    # Drop the 3 oldest windows of every task (fine-tuning validation windows).
    n_windows = forecasts.groupby("dataset")["window"].max() + 1
    forecasts = forecasts[forecasts["window"] < forecasts["dataset"].map(n_windows) - 3]
    return forecasts.reset_index(drop=True)


def subset_table(table: CombinationTable, models: list[str]) -> CombinationTable:
    columns = [c for c in table.frame.columns if c not in table.members]
    return CombinationTable(table.frame.loc[:, [*columns, *models]], models)


def combiners() -> list:
    return [
        EqualMean(),
        LinearCombiner("select_task", select_best, level="task"),
        LinearCombiner("nnls_task", nnls_weights, level="task"),
        LinearCombiner("nnls_anchor50", AnchoredWeights(nnls_weights, 0, 0.5), level="task"),
    ]


# --- costs


def cost_table(strategies: list[str], timings_path: str, n_windows: pd.Series) -> pd.DataFrame:
    """GPU seconds per strategy and task: one-time training and inference per forecast origin."""
    measured = pd.read_csv(timings_path)
    measured_strategies = set(measured["strategy"])
    rows = []
    for strategy in strategies:
        train, infer, source = {}, {}, None
        if strategy in TRAINING_RUNS:
            pattern, run_model = TRAINING_RUNS[strategy]
            paths = sorted(glob.glob(pattern))
            if not paths:
                continue
            tasks = json.loads(Path(paths[-1]).read_text())["tasks"]
            for task in tasks:
                if task["dataset"] not in n_windows:
                    continue
                train[task["dataset"]] = task.get("train_seconds", 0.0)
                infer[task["dataset"]] = task["inference_seconds"][run_model] / n_windows[task["dataset"]]
            source = "run record"
        if strategy in measured_strategies:
            rows_measured = measured[measured["strategy"] == strategy]
            infer = rows_measured.set_index("dataset")["seconds_per_window"].to_dict()
            source = "measured"
        for dataset, seconds in infer.items():
            if dataset not in n_windows:
                continue
            rows.append(
                {
                    "strategy": strategy,
                    "dataset": dataset,
                    "train_seconds": train.get(dataset, 0.0),
                    "inference_seconds_per_origin": seconds,
                    "timing_source": source,
                }
            )
    return pd.DataFrame(rows)


def accuracy_cost(aggregate: pd.DataFrame, costs: pd.DataFrame) -> pd.DataFrame:
    totals = costs.groupby("strategy").agg(
        one_time_gpu_minutes=("train_seconds", lambda s: s.sum() / 60),
        recurring_gpu_seconds_per_origin=("inference_seconds_per_origin", "sum"),
        timing_source=("timing_source", "first"),
    )
    rows = []
    for model, score in aggregate.set_index("model")["geomean_relative_mase"].items():
        if ":" in model:  # combination: sum of its members
            pool = model.split(":")[0]
            members = POOLS.get(pool) or SELECTION_POOLS.get(pool, [])
            if not set(members) <= set(totals.index):
                continue
            part = totals.loc[members]
            rows.append(
                {
                    "strategy": model,
                    "geomean_relative_mase": score,
                    "one_time_gpu_minutes": part["one_time_gpu_minutes"].sum(),
                    "recurring_gpu_seconds_per_origin": part["recurring_gpu_seconds_per_origin"].sum(),
                    "timing_source": "sum of members",
                }
            )
        elif model in totals.index:
            rows.append({"strategy": model, "geomean_relative_mase": score, **totals.loc[model].to_dict()})
    out = pd.DataFrame(rows)
    default = aggregate.set_index("model").loc["tfm_default", "geomean_relative_mase"]
    out["ratio_to_tfm_default"] = out["geomean_relative_mase"] / default
    return out.sort_values("geomean_relative_mase").reset_index(drop=True)


def break_even(costs: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Forecast origins after which strategy a (more one-time cost) becomes cheaper than b."""
    index = costs.set_index("strategy")
    rows = []
    for a, b in pairs:
        if a not in index.index or b not in index.index:
            continue
        extra_once = (index.loc[a, "one_time_gpu_minutes"] - index.loc[b, "one_time_gpu_minutes"]) * 60
        saving = index.loc[b, "recurring_gpu_seconds_per_origin"] - index.loc[a, "recurring_gpu_seconds_per_origin"]
        rows.append(
            {
                "a": a,
                "b": b,
                "extra_one_time_gpu_seconds": extra_once,
                "recurring_saving_gpu_seconds_per_origin": saving,
                "break_even_origins": extra_once / saving if saving > 0 else np.inf,
            }
        )
    return pd.DataFrame(rows)


# --- inference


def headline_tests(contrast_frame: pd.DataFrame, family: list[str]) -> pd.DataFrame:
    """Holm-adjust the bootstrap p-values of the ``family`` contrasts within each scheme.

    Holm controls the family-wise error rate under any dependence between the tests,
    which matters here: the contrasts share members and bootstrap replicates.
    """
    rows = contrast_frame[contrast_frame["contrast"].isin(family)].copy()
    rows["order"] = rows["contrast"].map({name: i for i, name in enumerate(family)})
    frames = []
    for scheme in rows["resample"].unique():
        part = rows[rows["resample"] == scheme].sort_values("order")
        frames.append(part.assign(p_holm=holm_adjust(part["p"].to_numpy()), scheme=scheme))
    columns = ["contrast", "estimate", "ci_low", "ci_high", "p", "p_holm", "scheme"]
    return pd.concat(frames, ignore_index=True)[columns]


# --- main


def main() -> None:
    args = parse_args()
    out = Path(args.outputs_dir)
    out.mkdir(parents=True, exist_ok=True)
    record: dict = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "args": vars(args)}

    forecasts = load_strategies()
    unknown = set(args.exclude_datasets) - set(forecasts["dataset"].unique())
    if unknown:
        raise SystemExit(f"Unknown datasets to exclude: {sorted(unknown)}")
    forecasts = forecasts[~forecasts["dataset"].isin(args.exclude_datasets)].reset_index(drop=True)
    scales = load_mase_scales([args.mase_scales])
    singles = sorted(forecasts["model"].unique())
    full = build_combination_table(forecasts, scales, singles)
    protocol = RollingProtocol()
    evaluated = protocol.evaluation_mask(full)
    record["evaluated_windows"] = {
        d: protocol.evaluation_windows(n) for d, n in full.n_windows.items()
    }

    combined = []
    pools = {**POOLS, **SELECTION_POOLS}
    record["pools"] = {}
    for pool, members in pools.items():
        if not set(members) <= set(singles):
            continue
        record["pools"][pool] = members
        table = subset_table(full, members)
        methods = combiners() if pool in POOLS else [combiners()[1]]
        for combiner in methods:
            result = rolling_combine(table, combiner, protocol)
            combined.append(result.forecasts.assign(model=f"{pool}:{combiner.name}"))
    rows = full.frame.loc[evaluated]
    long_singles = rows.melt(
        id_vars=["dataset", "unique_id", "window", "horizon", "ds", "forecast_horizon", "y_true"],
        value_vars=singles,
        var_name="model",
        value_name="y_pred",
    )[FORECAST_COLUMNS]
    evaluation = pd.concat([long_singles, *combined], ignore_index=True)
    models = sorted(evaluation["model"].unique())
    table = build_combination_table(evaluation, scales, models)

    single_eval = subset_table(full, singles)
    diversity = pd.concat(
        [anchor_pair_theory(single_eval, anchor, evaluated) for anchor in DIVERSITY_ANCHORS if anchor in singles],
        ignore_index=True,
    )
    (
        diversity.groupby(["anchor", "member"])
        .agg(
            median_rho=("rho", "median"),
            median_error_ratio=("error_ratio", "median"),
            median_optimal_vs_anchor=("optimal_vs_anchor", "median"),
            min_optimal_vs_anchor=("optimal_vs_anchor", "min"),
        )
        .reset_index()
        .to_csv(out / "diversity.csv", index=False)
    )

    relative = relative_to_baseline(task_mase(table), args.baseline)
    relative.to_csv(out / "task_scores.csv", index=False)
    aggregate = aggregate_relative(relative)
    aggregate.to_csv(out / "aggregate.csv", index=False)

    main_singles = [
        m for m in singles
        if m != args.baseline and not m.startswith("tfm_ctx") and m not in ("ets", "theta") and "diff" not in m
    ]
    regret_summary(regret_table(relative, main_singles)).to_csv(out / "regret_summary.csv", index=False)

    tested = [m for m in models if m not in (args.baseline, *REFERENCES)]
    tests = dm_tests(window_losses(table), tested, REFERENCES)
    tests.to_csv(out / "dm_tests.csv", index=False)

    gains = {
        name: {f"{pool}:{PRIMARY}": 1, member: -1}
        for name, (pool, member) in GAINS.items()
        if pool in record["pools"]
    }
    contrasts = dict(gains)
    for name, (a, b) in GAIN_DIFFERENCES.items():
        if a in gains and b in gains:
            terms: dict[str, float] = {}
            for model, power in [*gains[a].items(), *((m, -p) for m, p in gains[b].items())]:
                terms[model] = terms.get(model, 0) + power
            contrasts[name] = {m: p for m, p in terms.items() if p}
    for name, (trio, pair) in TABPFN_ADDED.items():
        if trio in record["pools"] and pair in record["pools"]:
            contrasts[name] = {f"{trio}:{PRIMARY}": 1, f"{pair}:{PRIMARY}": -1}
    available = set(models)
    for name, (extended, base) in MEMBERS_ADDED.items():
        if extended in available and base in available:
            contrasts[name] = {extended: 1, base: -1}
    for name, (a, b) in {**RATIOS, **COMBINATION_VS_SELECTION}.items():
        if a in available and b in available:
            contrasts[name] = {a: 1, b: -1}
    for name, (seeds, reference) in SEED_MEANS.items():
        if set(seeds) <= available and reference in available:
            contrasts[name] = {**{seed: 1 / len(seeds) for seed in seeds}, reference: -1}
    boot_frames, contrast_frames = [], []
    for resample in RESAMPLE_SCHEMES:
        replicates = bootstrap_replicates(
            table, args.baseline, n_boot=args.n_boot, seed=args.seed, resample=resample,
            block_length=args.block_length,
        )
        boot_frames.append(
            bootstrap_aggregate(
                table, args.baseline, REFERENCES, n_boot=args.n_boot, seed=args.seed,
                resample=resample, block_length=args.block_length,
            ).assign(resample=resample)
        )
        contrast_frames.append(
            bootstrap_contrasts(replicates, table.members, contrasts).assign(resample=resample)
        )
    pd.concat(boot_frames, ignore_index=True).to_csv(out / "bootstrap.csv", index=False)
    contrast_frame = pd.concat(contrast_frames, ignore_index=True)
    contrast_frame.to_csv(out / "gain_contrasts.csv", index=False)
    family = [name for name in HEADLINE_FAMILY if name in contrasts]
    record["headline_family"] = family
    record["headline_missing"] = [name for name in HEADLINE_FAMILY if name not in contrasts]
    if record["headline_missing"]:
        print(f"headline contrasts not available: {record['headline_missing']}")
    headline_tests(contrast_frame, family).to_csv(out / "headline_tests.csv", index=False)

    accuracy = accuracy_cost(aggregate, cost_table(singles, args.timings, pd.Series(full.n_windows) + 3))
    accuracy.to_csv(out / "accuracy_cost.csv", index=False)
    break_even(
        accuracy,
        [("tfm_lora", "tfm_long"), ("tfm_lora", "tfm_ctx8192"), ("tfm_lora", "tfm_default"),
         ("tfm_lora_long", "tfm_long")],
    ).to_csv(out / "break_even.csv", index=False)

    record["git"] = _git_metadata()
    (out / "run.json").write_text(json.dumps(record, indent=2, default=str))
    print(aggregate.head(25).to_string(index=False))
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
