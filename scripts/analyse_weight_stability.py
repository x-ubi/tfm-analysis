"""Weight stability of the combinations of the joint comparison: do weights fitted on past windows transfer?

Rebuilds the common evaluation set of scripts/run_strategy_comparison.py (same sources,
aliases, dropped fine-tuning validation windows, RollingProtocol) and reruns its
``nnls_task`` and ``nnls_anchor50`` combiners on pools of TimesFM + statistical members,
TimesFM + its differenced views, and TimesFM + Chronos-2 (reference). For every task and
evaluated window it compares the weights fitted on past windows with that window's
ex-post optimal (oracle) weights.

Loss scale: the NNLS combiners fit least squares on MASE-scaled forecasts and targets, so
all weights, oracles and gains here use the mean squared MASE-scaled error (rows with a
valid scale), M = E'E / n per window. A convex weight vector w then has MSE w'Mw.
Oracles minimise w'Mw over the simplex: per window (``oracle``) and with one weight vector
per task over all its evaluated windows (``task oracle``, the best stable weight). Because
the joint comparison scores MASE, ``task_l1_oracle`` is the stable weight vector minimising absolute
scaled error instead (the attainable MASE ceiling of a constant convex combination).
Gains are combination / anchor (TimesFM) and pooled over windows as ratios of sums;
``gain_mase_*`` is the same for mean absolute scaled error (the metric of the joint comparison).
``instability_cost`` = task oracle / window oracle (what one stable weight vector loses)
and ``transfer_cost`` = realised / task oracle (what estimating it on past windows loses).
Realised gains are also split into the tail (rows where TimesFM's absolute error is at
or above the task's --tail-quantile) and the remaining body.

Correlations across windows need MIN_CORR_WINDOWS (not M4 and ILI, 4 windows each). Null
reference: for i.i.d. window oracles, the correlation of the expanding-window fit with
the oracle is about -0.28 and the lag-1 autocorrelation about -0.08 (SD 0.26), for 14
windows with 3 extra training windows (simulation).

Writes to --outputs-dir: window_gains.csv (per task and window) and summary.csv (medians
over tasks per pool and combiner).

    uv run python scripts/analyse_weight_stability.py
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from timestransfer.combination import (
    AnchoredWeights,
    RollingProtocol,
    build_combination_table,
    load_mase_scales,
    rolling_combine,
)
from timestransfer.combination_analysis import _simplex_mse_weights

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_strategy_comparison import POOLS, combiners, load_strategies, subset_table  # noqa: E402

KINDS = {
    "default_stats": "stats",
    "long_stats": "stats",
    "default_diff": "diff",
    "long_diff": "diff",
    "default_pair": "pair",
    "long_pair": "pair",
}
COMBINERS = ("nnls_task", "nnls_anchor50")
MIN_CORR_WINDOWS = 6  # correlations across windows need at least this many windows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mase-scales", default="outputs/timesfm_config/metrics/mase_scales.csv")
    parser.add_argument("--outputs-dir", default="outputs/strategy_comparison/weight_stability")
    parser.add_argument(
        "--tail-quantile",
        type=float,
        default=0.95,
        help="Rows whose anchor absolute error is at or above this per-task quantile form the tail.",
    )
    parser.add_argument(
        "--task-scores",
        default="outputs/strategy_comparison/task_scores.csv",
        help="Per-task scores of the joint comparison, used only to check that the reconstruction matches.",
    )
    return parser.parse_args()


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < MIN_CORR_WINDOWS or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def window_errors(table) -> dict[tuple[str, int], np.ndarray]:
    """Signed MASE-scaled member errors (rows x members) per (dataset, window), valid rows."""
    signed = table.scaled_predictions - table.scaled_y[:, None]
    use = table.valid_scale
    out = {}
    for code, dataset in enumerate(table.datasets):
        for window in range(table.n_windows[dataset]):
            rows = use & (table.dataset_codes == code) & (table.window == window)
            out[(dataset, window)] = signed[rows]
    return out


def _gain(weights: np.ndarray, moments: np.ndarray, anchor: int = 0) -> float:
    return float(weights @ moments @ weights / moments[anchor, anchor])


def _simplex_grid(n_members: int, step: float) -> np.ndarray:
    k = round(1 / step)
    tail = [c for c in itertools.product(range(k + 1), repeat=n_members - 1) if sum(c) <= k]
    points = np.array(tail, dtype=float) * step
    return np.column_stack([1 - points.sum(axis=1), points])


def l1_simplex_weights(errors: np.ndarray, step: float = 0.01) -> np.ndarray:
    """argmin_w sum |errors @ w| over the simplex (the MASE-optimal convex weights): a grid
    with spacing ``step``, then a grid with spacing step / 10 around its best point."""

    def best(candidates: np.ndarray) -> np.ndarray:
        chunks = np.array_split(candidates, max(1, len(candidates) // 512))
        losses = np.concatenate([np.abs(errors @ chunk.T).sum(axis=0) for chunk in chunks])
        return candidates[np.argmin(losses)]

    n_members = errors.shape[1]
    coarse = best(_simplex_grid(n_members, step))
    offsets = np.array(
        list(itertools.product(np.arange(-10, 11) * step / 10, repeat=n_members - 1))
    )
    fine = coarse[1:] + offsets
    fine = np.column_stack([1 - fine.sum(axis=1), fine])
    return best(np.vstack([coarse, fine[(fine >= 0).all(axis=1)]]))


def task_structure(
    pool: str, members: list[str], errors: dict, sse: dict, evaluated: dict
) -> pd.DataFrame:
    """Per task, over its evaluated windows: the MASE-optimal stable weights and their MASE
    gain (``task_l1_oracle``), the best stable two-member (anchor + one) MSE oracle gain, and
    the uncentred correlation of the non-anchor members' errors relative to the anchor,
    corr(e_1 - e_0, e_2 - e_0) (near 1: the added members bring the same correction)."""
    rows = []
    for dataset, windows in evaluated.items():
        total = sum(sse[(dataset, k)] for k in windows)
        stacked = np.concatenate([errors[(dataset, k)] for k in windows])
        l1 = l1_simplex_weights(stacked)
        pairs = [
            _gain(
                _simplex_mse_weights(total[np.ix_([0, j], [0, j])]), total[np.ix_([0, j], [0, j])]
            )
            for j in range(1, len(members))
        ]
        row = {
            "pool": pool,
            "dataset": dataset,
            "gain_mase_task_l1_oracle": np.abs(stacked @ l1).sum() / np.abs(stacked[:, 0]).sum(),
            "anchor_w_task_l1_oracle": l1[0],
            "gain_mse_task_oracle_best_pair": min(pairs),
        }
        if len(members) == 3:  # second moments of d_j = e_j - e_0 from the error moments
            d11 = total[1, 1] - 2 * total[0, 1] + total[0, 0]
            d22 = total[2, 2] - 2 * total[0, 2] + total[0, 0]
            d12 = total[1, 2] - total[0, 1] - total[0, 2] + total[0, 0]
            row["added_members_correction_corr"] = d12 / np.sqrt(d11 * d22)
        rows.append(row)
    return pd.DataFrame(rows)


def analyse_pool(pool: str, table, protocol: RollingProtocol, selected: list, tail_quantile: float):
    """Per-window weights and gains of each selected combiner on one pool."""
    members = list(table.members)
    anchor = 0  # the TimesFM member comes first in every pool
    errors = window_errors(table)
    sse = {key: e.T @ e for key, e in errors.items()}
    evaluated = {d: protocol.evaluation_windows(n) for d, n in table.n_windows.items()}
    oracle = {(d, k): _simplex_mse_weights(sse[(d, k)]) for d, ks in evaluated.items() for k in ks}
    task_oracle = {
        d: _simplex_mse_weights(sum(sse[(d, k)] for k in ks)) for d, ks in evaluated.items()
    }
    # Tail rows: the anchor's largest absolute errors over the task's evaluated windows.
    threshold = {
        d: np.quantile(
            np.abs(np.concatenate([errors[(d, k)][:, anchor] for k in ks])), tail_quantile
        )
        for d, ks in evaluated.items()
    }

    weight_rows, gain_rows = [], []
    for combiner in selected:
        fitted = rolling_combine(table, combiner, protocol).weights
        columns = [f"w_{m}" for m in members]
        strength = combiner.fitter.strength if isinstance(combiner.fitter, AnchoredWeights) else 0.0
        for record in fitted.itertuples(index=False):
            d, k = record.dataset, int(record.window)
            e = errors[(d, k)]
            train = sum(sse[(d, j)] for j in protocol.training_windows(k, table.n_windows[d]))
            # The same combiner with an exact simplex least-squares fit instead of NNLS + renormalising.
            w_simplex = (1 - strength) * _simplex_mse_weights(train)
            w_simplex[anchor] += strength
            candidates = {
                "anchor": np.eye(len(members))[anchor],
                "realised": np.array([getattr(record, c) for c in columns], dtype=float),
                "oracle": oracle[(d, k)],
                "task_oracle": task_oracle[d],
                "past_simplex": w_simplex,
            }
            w_fit, w_orc = candidates["realised"], candidates["oracle"]
            base = {
                "pool": pool,
                "kind": KINDS[pool],
                "combiner": combiner.name,
                "dataset": d,
                "window": k,
            }
            row = {**base, "n_rows": len(e)}
            tail = np.abs(e[:, anchor]) >= threshold[d]
            for name, w in candidates.items():
                combined = e @ w
                row[f"{name}_sse"] = combined @ combined
                row[f"{name}_sae"] = np.abs(combined).sum()
                if name in ("anchor", "realised"):
                    row[f"{name}_sse_tail"] = combined[tail] @ combined[tail]
                    row[f"{name}_sae_tail"] = np.abs(combined[tail]).sum()
            row["gain_train"] = _gain(w_fit, train)
            row["anchor_w_fitted"] = w_fit[anchor]
            row["anchor_w_oracle"] = w_orc[anchor]
            row["anchor_w_past_simplex"] = w_simplex[anchor]
            row["weight_error_tv"] = 0.5 * np.abs(w_fit - w_orc).sum()
            row["task_weight_error_tv"] = 0.5 * np.abs(w_fit - candidates["task_oracle"]).sum()
            gain_rows.append(row)
            for j, member in enumerate(members):
                weight_rows.append(
                    {
                        **base,
                        "member": member,
                        "is_anchor": j == anchor,
                        "fitted": w_fit[j],
                        "oracle": w_orc[j],
                        "task_oracle": candidates["task_oracle"][j],
                    }
                )
    gains = pd.DataFrame(gain_rows)
    for name in ("realised", "oracle", "task_oracle", "past_simplex"):
        gains[f"gain_mse_{name}"] = gains[f"{name}_sse"] / gains["anchor_sse"]
        gains[f"gain_mase_{name}"] = gains[f"{name}_sae"] / gains["anchor_sae"]
    return pd.DataFrame(weight_rows), gains, task_structure(pool, members, errors, sse, evaluated)


def member_stability(weights: pd.DataFrame) -> pd.DataFrame:
    """Per pool x combiner x task x member: variability of fitted and oracle weights."""
    rows = []
    keys = ["pool", "kind", "combiner", "dataset", "member", "is_anchor"]
    for key, group in weights.groupby(keys, sort=False):
        group = group.sort_values("window")  # window k + 1 precedes window k
        fit, orc = group["fitted"].to_numpy(), group["oracle"].to_numpy()
        task_oracle = group["task_oracle"].iloc[0]
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "n_windows": len(group),
                "fitted_mean": fit.mean(),
                "fitted_sd": fit.std(ddof=1),
                "fitted_mean_abs_change": np.abs(np.diff(fit)).mean(),
                "oracle_mean": orc.mean(),
                "oracle_sd": orc.std(ddof=1),
                "oracle_mean_abs_change": np.abs(np.diff(orc)).mean(),
                "oracle_lag1_corr": _corr(orc[:-1], orc[1:]),
                "oracle_zero_share": float(np.mean(orc < 1e-6)),
                "task_oracle": task_oracle,
                "fit_oracle_corr": _corr(fit, orc),
                "fit_oracle_mean_abs_gap": np.abs(fit - orc).mean(),
                "fit_minus_oracle": (fit - orc).mean(),
                "fit_minus_task_oracle": fit.mean() - task_oracle,
                "fit_task_oracle_mean_abs_gap": np.abs(fit - task_oracle).mean(),
            }
        )
    return pd.DataFrame(rows)


def _capture(realised: float, reference: float) -> float:
    """Share of the reference's MSE reduction achieved (NaN if the reference gains nothing)."""
    return (1 - realised) / (1 - reference) if 1 - reference > 1e-9 else np.nan


def _part_gain(group: pd.DataFrame, loss: str, part: str) -> float:
    tail = group[f"realised_{loss}_tail"].sum(), group[f"anchor_{loss}_tail"].sum()
    if part == "tail":
        return tail[0] / tail[1]
    return (group[f"realised_{loss}"].sum() - tail[0]) / (group[f"anchor_{loss}"].sum() - tail[1])


def task_gains(gains: pd.DataFrame, structure: pd.DataFrame) -> pd.DataFrame:
    """Per pool x combiner x task: pooled gains, their decomposition and persistence."""
    rows = []
    keys = ["pool", "kind", "combiner", "dataset"]
    for key, group in gains.groupby(keys, sort=False):
        group = group.sort_values("window")
        a_sse, a_sae = group["anchor_sse"].sum(), group["anchor_sae"].sum()
        mse = {
            n: group[f"{n}_sse"].sum() / a_sse
            for n in ("realised", "oracle", "task_oracle", "past_simplex")
        }
        mase = {
            n: group[f"{n}_sae"].sum() / a_sae
            for n in ("realised", "oracle", "task_oracle", "past_simplex")
        }
        log_oracle = np.log(group["gain_mse_oracle"].to_numpy())
        log_realised = np.log(group["gain_mse_realised"].to_numpy())
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "n_windows": len(group),
                "gain_mse_realised": mse["realised"],
                "gain_mse_window_oracle": mse["oracle"],
                "gain_mse_task_oracle": mse["task_oracle"],
                "gain_mse_past_simplex": mse["past_simplex"],
                "gain_mse_train_median": group["gain_train"].median(),
                "gain_mase_realised": mase["realised"],
                "gain_mase_window_oracle": mase["oracle"],
                "gain_mase_task_oracle": mase["task_oracle"],
                "gain_mase_past_simplex": mase["past_simplex"],
                # Realised gains on the anchor's largest errors (tail) and on the other rows.
                **{
                    f"gain_{metric}_{part}": _part_gain(group, loss, part)
                    for metric, loss in (("mse", "sse"), ("mase", "sae"))
                    for part in ("tail", "body")
                },
                # >= 1: loss from one stable weight vector instead of per-window optima.
                "instability_cost": mse["task_oracle"] / mse["oracle"],
                # realised / best stable weight: loss from estimating it on past windows.
                "transfer_cost": mse["realised"] / mse["task_oracle"],
                "capture_window_oracle": _capture(mse["realised"], mse["oracle"]),
                "capture_task_oracle": _capture(mse["realised"], mse["task_oracle"]),
                "share_windows_beat_mse": float(np.mean(group["gain_mse_realised"] < 1)),
                "share_windows_beat_mase": float(np.mean(group["gain_mase_realised"] < 1)),
                "oracle_gain_lag1_corr": _corr(log_oracle[:-1], log_oracle[1:]),
                "realised_gain_lag1_corr": _corr(log_realised[:-1], log_realised[1:]),
                "oracle_realised_gain_corr": _corr(log_oracle, log_realised),
                "weight_error_tv_mean": group["weight_error_tv"].mean(),
                "task_weight_error_tv_mean": group["task_weight_error_tv"].mean(),
            }
        )
    out = pd.DataFrame(rows).merge(structure, on=["pool", "dataset"], how="left")
    out["trio_vs_best_pair"] = out["gain_mse_task_oracle"] / out["gain_mse_task_oracle_best_pair"]
    return out


def summarise(tasks: pd.DataFrame, stability: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Medians over tasks of the task metrics and of the anchor weight's stability, plus
    geometric means over tasks of the gains (the aggregate of the joint comparison for gain_mase_realised)."""
    ids = ("pool", "kind", "combiner", "dataset", "n_windows")
    metrics = [c for c in tasks.columns if c not in ids]
    grouped = tasks.groupby(by, sort=False)
    out = grouped[metrics].median()
    gains = [c for c in metrics if c.startswith("gain_")]
    out = out.join(
        np.exp(np.log(tasks[gains]).groupby([tasks[c] for c in by], sort=False).mean()).add_prefix(
            "geomean_"
        )
    )
    out["n_tasks"] = grouped.size()
    out["tasks_beat_mase"] = (
        (tasks["gain_mase_realised"] < 1).groupby([tasks[c] for c in by], sort=False).sum()
    )
    anchor = stability[stability["is_anchor"]]
    columns = [
        "fitted_mean",
        "fitted_sd",
        "fitted_mean_abs_change",
        "oracle_mean",
        "oracle_sd",
        "oracle_mean_abs_change",
        "oracle_lag1_corr",
        "task_oracle",
        "fit_oracle_corr",
        "fit_oracle_mean_abs_gap",
        "fit_minus_oracle",
        "fit_minus_task_oracle",
        "fit_task_oracle_mean_abs_gap",
    ]
    anchored = anchor.groupby(by, sort=False)[columns].median().add_prefix("anchor_w_")
    return out.join(anchored).reset_index()


def check_against_step4(tasks: pd.DataFrame, path: str) -> None:
    """Compare reconstructed pooled MASE gains with the task scores of the joint comparison."""
    if not Path(path).exists():
        print(f"check against the joint comparison skipped: {path} not found")
        return
    scores = pd.read_csv(path).set_index(["dataset", "model"])["mase"]
    deviations = []
    for row in tasks.itertuples(index=False):
        model, anchor = f"{row.pool}:{row.combiner}", POOLS[row.pool][0]
        if (row.dataset, model) in scores.index:
            step4 = scores[(row.dataset, model)] / scores[(row.dataset, anchor)]
            deviations.append(abs(row.gain_mase_realised / step4 - 1))
    print(
        f"check against the joint comparison: {len(deviations)} task gains, max relative deviation {max(deviations):.2e}"
    )


def main() -> None:
    args = parse_args()
    out = Path(args.outputs_dir)
    out.mkdir(parents=True, exist_ok=True)

    forecasts = load_strategies()
    needed = sorted({m for pool in KINDS for m in POOLS[pool]})
    missing = sorted(set(needed) - set(forecasts["model"]))
    if missing:
        raise SystemExit(f"Missing member forecasts: {missing}")
    forecasts = forecasts[forecasts["model"].isin(needed)]
    full = build_combination_table(forecasts, load_mase_scales([args.mase_scales]), needed)
    protocol = RollingProtocol()
    selected = [c for c in combiners() if c.name in COMBINERS]

    parts = [
        analyse_pool(p, subset_table(full, POOLS[p]), protocol, selected, args.tail_quantile)
        for p in KINDS
    ]
    weights, gains, structure = (pd.concat(frames, ignore_index=True) for frames in zip(*parts))
    stability = member_stability(weights)
    tasks = task_gains(gains, structure)
    check_against_step4(tasks, args.task_scores)

    gains.to_csv(out / "window_gains.csv", index=False)
    summary = summarise(tasks, stability, ["pool", "kind", "combiner"])
    summary.to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 12):
        print(summary.set_index(["pool", "combiner"]).iloc[:, 1:].round(3).T.to_string())
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
