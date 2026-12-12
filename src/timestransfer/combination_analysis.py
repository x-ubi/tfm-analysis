"""Analyses of member and combined forecasts: accuracy, statistical inference, diversity,
granularity and data requirements.

Everything works on a CombinationTable whose "members" are the models being analysed,
so all models are compared on identical rows. Errors are in MASE-scaled space: rows
without a valid seasonal-naive scale are excluded, exactly as in panel MASE.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from timestransfer.combination import (
    CombinationTable,
    Combiner,
    RollingProtocol,
    rolling_combine,
)

# --- accuracy at task level


def task_mase(table: CombinationTable) -> pd.DataFrame:
    """Panel MASE per (dataset, model) over the table's rows with a valid scale."""
    valid = table.valid_scale
    errors = np.abs(table.scaled_predictions - table.scaled_y[:, None])[valid]
    codes = table.dataset_codes[valid]
    counts = np.bincount(codes, minlength=len(table.datasets)).astype(float)
    rows = []
    for column, model in enumerate(table.members):
        sums = np.bincount(codes, weights=errors[:, column], minlength=len(table.datasets))
        for code, dataset in enumerate(table.datasets):
            mase = sums[code] / counts[code] if counts[code] else np.nan
            rows.append({"dataset": dataset, "model": model, "mase": mase})
    return pd.DataFrame(rows)


def relative_to_baseline(scores: pd.DataFrame, baseline: str) -> pd.DataFrame:
    """Add ``relative_mase`` = task MASE / baseline task MASE on the same rows."""
    base = scores[scores["model"] == baseline].set_index("dataset")["mase"]
    if base.empty:
        raise ValueError(f"Baseline {baseline!r} is not among the scored models.")
    out = scores.copy()
    out["relative_mase"] = out["mase"] / out["dataset"].map(base)
    return out


def aggregate_relative(relative: pd.DataFrame) -> pd.DataFrame:
    """Geometric mean of relative MASE over tasks, per model (sorted, best first)."""
    grouped = relative.groupby("model")["relative_mase"]
    out = pd.DataFrame(
        {
            "n_tasks": grouped.size(),
            "geomean_relative_mase": grouped.apply(lambda v: float(np.exp(np.log(v).mean()))),
        }
    )
    return out.sort_values("geomean_relative_mase").reset_index()


def regret_table(relative: pd.DataFrame, reference_models: Sequence[str]) -> pd.DataFrame:
    """Per task: relative MASE / that of the ex-post best of ``reference_models``."""
    pivot = relative.pivot(index="dataset", columns="model", values="relative_mase")
    best = pivot.loc[:, list(reference_models)].min(axis=1)
    regret = pivot.div(best, axis=0)
    return regret.reset_index().melt(id_vars="dataset", var_name="model", value_name="regret")


def regret_summary(regret: pd.DataFrame, threshold: float = 1.10) -> pd.DataFrame:
    grouped = regret.groupby("model")["regret"]
    out = pd.DataFrame(
        {
            "max_regret": grouped.max(),
            "mean_regret": grouped.mean(),
            f"tasks_above_{threshold:.2f}": grouped.apply(lambda v: int((v > threshold).sum())),
        }
    )
    return out.sort_values(["max_regret", "mean_regret"]).reset_index()


# --- inference


def window_losses(table: CombinationTable) -> pd.DataFrame:
    """Series-averaged MASE per (dataset, window, model): the per-origin loss for DM tests."""
    valid = table.valid_scale
    errors = np.abs(table.scaled_predictions - table.scaled_y[:, None])[valid]
    n_windows = int(table.window.max()) + 1
    cell = table.dataset_codes[valid] * n_windows + table.window[valid]
    size = len(table.datasets) * n_windows
    counts = np.bincount(cell, minlength=size).astype(float)
    present = np.flatnonzero(counts)
    frames = []
    for column, model in enumerate(table.members):
        sums = np.bincount(cell, weights=errors[:, column], minlength=size)
        frames.append(
            pd.DataFrame(
                {
                    "dataset": [table.datasets[c // n_windows] for c in present],
                    "window": present % n_windows,
                    "model": model,
                    "loss": sums[present] / counts[present],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def diebold_mariano(loss_differences: np.ndarray, max_lag: int | None = None) -> dict[str, float]:
    """Diebold-Mariano test of zero mean loss difference with a Newey-West long-run variance.

    Uses the Harvey-Leybourne-Newbold small-sample factor for one-step comparisons and a
    Student-t reference with T-1 degrees of freedom; ``max_lag`` defaults to floor(T^(1/3)).
    Negative statistics mean the first model has the lower loss.
    """
    d = np.asarray(loss_differences, dtype=float)
    n = len(d)
    if n < 3:
        return {
            "n": n,
            "mean_diff": float(np.mean(d)) if n else np.nan,
            "stat": np.nan,
            "p": np.nan,
        }
    lag = int(np.floor(n ** (1 / 3))) if max_lag is None else int(max_lag)
    centered = d - d.mean()
    variance = float(centered @ centered) / n
    for k in range(1, min(lag, n - 1) + 1):
        autocovariance = float(centered[k:] @ centered[:-k]) / n
        variance += 2 * (1 - k / (lag + 1)) * autocovariance
    if variance <= 0:
        variance = float(centered @ centered) / n
    if variance <= 0:
        return {"n": n, "mean_diff": float(d.mean()), "stat": np.nan, "p": np.nan}
    stat = d.mean() / np.sqrt(variance / n) * np.sqrt((n - 1) / n)
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"n": n, "mean_diff": float(d.mean()), "stat": float(stat), "p": float(p)}


def holm_adjust(pvalues: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (NaNs are left out and kept as NaN)."""
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid], kind="stable")]
    m = len(order)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def dm_tests(
    losses: pd.DataFrame,
    models: Sequence[str],
    references: Sequence[str],
    best_member_pool: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Per-task DM tests of each model against each reference, Holm-adjusted across tasks.

    The reference "best_member" is, per task, the member of ``best_member_pool`` with the
    lowest mean window loss (chosen ex post, so the comparison is deliberately harsh).
    """
    pivot = losses.pivot_table(index=["dataset", "window"], columns="model", values="loss")
    rows = []
    for dataset, frame in pivot.groupby(level="dataset"):
        frame = frame.droplevel("dataset").sort_index()
        for reference in references:
            if reference == "best_member":
                if not best_member_pool:
                    raise ValueError("best_member needs best_member_pool.")
                ref_model = str(frame.loc[:, list(best_member_pool)].mean().idxmin())
            else:
                ref_model = reference
            for model in models:
                if model == ref_model:
                    continue
                d = (frame[model] - frame[ref_model]).to_numpy(dtype=float)
                result = diebold_mariano(d)
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "reference": reference,
                        "reference_model": ref_model,
                        **result,
                        "relative_change": float(frame[model].mean() / frame[ref_model].mean() - 1),
                        "window_win_share": float(np.mean(d < 0)),
                    }
                )
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for _, index in out.groupby(["model", "reference"]).groups.items():
        out.loc[index, "p_holm"] = holm_adjust(out.loc[index, "p"].to_numpy())
    return out


RESAMPLE_SCHEMES = ("series", "windows", "both", "blocks", "series_blocks")


def _block_window_counts(
    rng: np.random.Generator, n_windows: int, n_boot: int, block_length: int
) -> np.ndarray:
    """Circular moving-block bootstrap over consecutive windows: (n_boot, n_windows) counts."""
    length = max(1, min(block_length, n_windows))
    n_blocks = -(-n_windows // length)
    starts = rng.integers(0, n_windows, size=(n_boot, n_blocks))
    drawn = (starts[..., None] + np.arange(length)).reshape(n_boot, -1)[:, :n_windows] % n_windows
    counts = np.zeros((n_boot, n_windows))
    np.add.at(counts, (np.arange(n_boot)[:, None], drawn), 1.0)
    return counts


def bootstrap_replicates(
    table: CombinationTable,
    baseline: str,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    resample: str = "series",
    block_length: int = 3,
) -> np.ndarray:
    """Aggregate relative MASE per model: row 0 is the estimate, rows 1.. the replicates.

    Stratified by task. ``resample`` picks the units drawn with replacement within each
    task: "series" (whole series with all their windows; conditional on the observed
    windows), "windows" (whole windows with all their series; the forecast origins are the
    uncertain part), "both" (independent series and window draws), "blocks" (circular
    moving blocks of ``block_length`` consecutive windows, for dependence between nearby
    origins) or "series_blocks" (series and window blocks).
    """
    if resample not in RESAMPLE_SCHEMES:
        raise ValueError(f"resample must be one of {RESAMPLE_SCHEMES}.")
    rng = np.random.default_rng(seed)
    valid = table.valid_scale
    errors = np.abs(table.scaled_predictions - table.scaled_y[:, None])[valid]
    series = table.series_codes[valid]
    windows = table.window[valid]
    datasets = table.dataset_codes[valid]
    n_models = len(table.members)
    base = table.members.index(baseline)
    log_relative = np.zeros((n_boot + 1, n_models))
    for code in range(len(table.datasets)):
        in_task = datasets == code
        series_ids, series_index = np.unique(series[in_task], return_inverse=True)
        window_ids, window_index = np.unique(windows[in_task], return_inverse=True)
        n_series, n_windows = len(series_ids), len(window_ids)
        cell = series_index * n_windows + window_index
        size = n_series * n_windows
        counts = np.bincount(cell, minlength=size).astype(float).reshape(n_series, n_windows)
        sums = np.stack(
            [
                np.bincount(cell, weights=errors[in_task, m], minlength=size).reshape(
                    n_series, n_windows
                )
                for m in range(n_models)
            ],
            axis=-1,
        )
        series_weights = np.ones((n_boot + 1, n_series))
        window_weights = np.ones((n_boot + 1, n_windows))
        if resample in ("series", "both", "series_blocks"):
            series_weights[1:] = rng.multinomial(
                n_series, np.full(n_series, 1.0 / n_series), size=n_boot
            )
        if resample in ("windows", "both"):
            window_weights[1:] = rng.multinomial(
                n_windows, np.full(n_windows, 1.0 / n_windows), size=n_boot
            )
        if resample in ("blocks", "series_blocks"):
            window_weights[1:] = _block_window_counts(rng, n_windows, n_boot, block_length)
        weighted_sums = (series_weights @ sums.reshape(n_series, -1)).reshape(
            n_boot + 1, n_windows, n_models
        )
        numerator = np.einsum("bwm,bw->bm", weighted_sums, window_weights)
        denominator = np.einsum("bw,bw->b", series_weights @ counts, window_weights)
        mase = numerator / denominator[:, None]
        log_relative += np.log(mase / mase[:, [base]])
    return np.exp(log_relative / len(table.datasets))


def bootstrap_aggregate(
    table: CombinationTable,
    baseline: str,
    references: Sequence[str],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
    resample: str = "series",
    block_length: int = 3,
) -> pd.DataFrame:
    """Bootstrap of the aggregate relative MASE (see ``bootstrap_replicates``).

    Reports each model's aggregate and its ratio to each reference.
    """
    aggregate = bootstrap_replicates(
        table, baseline, n_boot=n_boot, seed=seed, resample=resample, block_length=block_length
    )
    alpha = (1 - level) / 2
    rows = []
    for column, model in enumerate(table.members):
        values = aggregate[1:, column]
        rows.append(
            {
                "model": model,
                "comparison": "aggregate",
                "estimate": aggregate[0, column],
                "ci_low": np.quantile(values, alpha),
                "ci_high": np.quantile(values, 1 - alpha),
            }
        )
        for reference in references:
            ref = table.members.index(reference)
            if ref == column:
                continue
            ratio = aggregate[:, column] / aggregate[:, ref]
            rows.append(
                {
                    "model": model,
                    "comparison": f"ratio_to_{reference}",
                    "estimate": ratio[0],
                    "ci_low": np.quantile(ratio[1:], alpha),
                    "ci_high": np.quantile(ratio[1:], 1 - alpha),
                    "share_below_1": float(np.mean(ratio[1:] < 1)),
                }
            )
    return pd.DataFrame(rows)


def bootstrap_p_value(values: np.ndarray, null: float = 1.0) -> float:
    """Two-sided bootstrap p-value for ``null`` from the replicates ``values`` of a statistic.

    Inverts the equal-tailed percentile interval, the interval reported next to it: p is
    twice the smaller share k / B of replicates on either side of ``null``, the smallest
    1 - level at which that interval excludes ``null``. Replicates equal to ``null`` count
    on both sides (conservative). The Monte Carlo +1 correction, p = 2 (k + 1) / (B + 1),
    keeps p above 0, which B replicates cannot resolve (floor 2 / (B + 1), about 1 / B).
    For B = 2000, p < 0.05 if and only if k <= 49, and then the 95% interval
    (np.quantile) excludes ``null``; it can also exclude it at k = 50 through
    interpolation, so the test is at most one replicate more conservative than the
    interval.
    """
    v = np.asarray(values, dtype=float)
    if not len(v):
        return np.nan
    k = min(int(np.sum(v <= null)), int(np.sum(v >= null)))
    return float(min(1.0, 2 * (k + 1) / (len(v) + 1)))


def bootstrap_contrasts(
    replicates: np.ndarray,
    members: Sequence[str],
    contrasts: dict[str, dict[str, float]],
    level: float = 0.95,
) -> pd.DataFrame:
    """Intervals for products of aggregate powers, e.g. a ratio of two ratios.

    ``contrasts`` maps a name to {model: exponent}; {"a": 1, "b": -1} is a / b, and
    {"a": 1, "b": -1, "c": -1, "d": 1} compares the ratio a / b with c / d (below 1: a
    gains more over b than c over d). ``replicates`` comes from ``bootstrap_replicates``.
    ``p`` is the unadjusted two-sided p-value of the contrast being 1
    (``bootstrap_p_value``).
    """
    index = {model: i for i, model in enumerate(members)}
    log_aggregate = np.log(replicates)
    alpha = (1 - level) / 2
    rows = []
    for name, terms in contrasts.items():
        value = np.exp(sum(power * log_aggregate[:, index[m]] for m, power in terms.items()))
        rows.append(
            {
                "contrast": name,
                "terms": ", ".join(f"{m}^{p:g}" for m, p in terms.items()),
                "estimate": value[0],
                "ci_low": np.quantile(value[1:], alpha),
                "ci_high": np.quantile(value[1:], 1 - alpha),
                "share_below_1": float(np.mean(value[1:] < 1)),
                "p": bootstrap_p_value(value[1:]),
            }
        )
    return pd.DataFrame(rows)


# --- diversity


def residual_summary(table: CombinationTable, mask: np.ndarray | None = None) -> pd.DataFrame:
    """Per task and member, residuals e = (forecast - actual) / MASE scale over all points.

    ``bias`` is the mean residual (positive: over-forecasting), ``sd`` its standard
    deviation, ``mae`` the mean absolute residual (the task's pooled MASE) and ``rmse``.
    """
    use = table.valid_scale if mask is None else table.valid_scale & mask
    signed = table.scaled_predictions - table.scaled_y[:, None]
    rows = []
    for code, dataset in enumerate(table.datasets):
        errors = signed[use & (table.dataset_codes == code)]
        for column, model in enumerate(table.members):
            e = errors[:, column]
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "n_points": len(e),
                    "bias": float(e.mean()),
                    "sd": float(e.std()),
                    "mae": float(np.abs(e).mean()),
                    "rmse": float(np.sqrt(np.mean(e**2))),
                }
            )
    return pd.DataFrame(rows)


def residual_correlations(table: CombinationTable, mask: np.ndarray | None = None) -> pd.DataFrame:
    """Pairwise correlation of member residuals per task, three ways.

    ``pearson`` and ``spearman`` pool all points of the task (scaled residuals);
    ``series_median`` is the median over series of the Pearson correlation computed within
    each series, so differences between series cannot drive it. Series where a member's
    residuals are constant are skipped for that pair.
    """
    use = table.valid_scale if mask is None else table.valid_scale & mask
    signed = table.scaled_predictions - table.scaled_y[:, None]
    rows = []
    for code, dataset in enumerate(table.datasets):
        in_task = use & (table.dataset_codes == code)
        errors = signed[in_task]
        series = table.series_codes[in_task]
        order = np.argsort(series, kind="stable")
        bounds = np.flatnonzero(np.diff(series[order])) + 1
        groups = np.split(order, bounds)
        for i, a in enumerate(table.members):
            for j in range(i + 1, len(table.members)):
                x, y = errors[:, i], errors[:, j]
                within = []
                for g in groups:
                    xs, ys = x[g], y[g]
                    if len(g) > 2 and xs.std() > 0 and ys.std() > 0:
                        within.append(np.corrcoef(xs, ys)[0, 1])
                rows.append(
                    {
                        "dataset": dataset,
                        "member_a": a,
                        "member_b": table.members[j],
                        "pearson": float(np.corrcoef(x, y)[0, 1]),
                        "spearman": float(stats.spearmanr(x, y).statistic),
                        "series_median": float(np.median(within)) if within else np.nan,
                        "series_q25": float(np.quantile(within, 0.25)) if within else np.nan,
                        "series_q75": float(np.quantile(within, 0.75)) if within else np.nan,
                        "n_series": len(within),
                    }
                )
    return pd.DataFrame(rows)


def shared_error_decomposition(
    table: CombinationTable, mask: np.ndarray | None = None
) -> pd.DataFrame:
    """Split member errors into a shared and a member-specific part, per task.

    With e_m the signed scaled error of member m, the shared error is the equal-weight
    mean c = mean_m e_m and the specific parts are s_m = e_m - c. Because the s_m sum to
    zero, mean member MSE = E[c^2] + mean_m E[s_m^2] exactly; ``shared_share`` is
    E[c^2] / mean member MSE (= 1 - ambiguity ratio). ``first_pc_share`` is the share of
    the error covariance carried by its first principal component, a scale-free check
    that does not depend on equal weights.
    """
    use = table.valid_scale if mask is None else table.valid_scale & mask
    signed = table.scaled_predictions - table.scaled_y[:, None]
    rows = []
    for code, dataset in enumerate(table.datasets):
        errors = signed[use & (table.dataset_codes == code)]
        shared = errors.mean(axis=1)
        specific = errors - shared[:, None]
        mean_member_mse = float(np.mean(errors**2))
        eigenvalues = np.linalg.eigvalsh(np.cov(errors, rowvar=False))
        rows.append(
            {
                "dataset": dataset,
                "mean_member_mse": mean_member_mse,
                "shared_mse": float(np.mean(shared**2)),
                "specific_mse": float(np.mean(specific**2)),
                "shared_share": float(np.mean(shared**2)) / mean_member_mse,
                "first_pc_share": float(eigenvalues[-1] / eigenvalues.sum()),
            }
        )
    return pd.DataFrame(rows)


def _simplex_mse_weights(moments: np.ndarray) -> np.ndarray:
    """Exact argmin_w w'Mw over the probability simplex for a handful of members.

    The optimum is the sum-to-one optimum M_S^-1 1 / 1'M_S^-1 1 on some support S, so
    every support is tried and the best nonnegative candidate kept (2^n - 1 small solves).
    """
    n = len(moments)
    best_weights, best_value = None, np.inf
    for mask in range(1, 2**n):
        support = [i for i in range(n) if mask >> i & 1]
        sub = moments[np.ix_(support, support)]
        try:
            raw = np.linalg.solve(sub, np.ones(len(support)))
        except np.linalg.LinAlgError:
            continue
        if raw.sum() <= 0 or np.any(raw < -1e-12):
            continue
        weights = np.zeros(n)
        weights[support] = np.maximum(raw, 0) / raw.sum()
        value = float(weights @ moments @ weights)
        if value < best_value:
            best_weights, best_value = weights, value
    return best_weights


def combination_bound(table: CombinationTable, mask: np.ndarray | None = None) -> pd.DataFrame:
    """Ex-post optimal fixed weights per task: the most any fixed linear combination of
    the members could have reduced squared scaled error, relative to the best member.

    M is the second-moment matrix of signed scaled errors (bias included), so a weight
    vector w with sum 1 has MSE w'Mw. ``unconstrained`` uses w ~ M^-1 1 (Bates-Granger
    with free signs), ``simplex`` restricts w to nonnegative weights summing to one (the
    NNLS combiners' constraint), ``equal`` is the equal mean. All are in-sample upper
    bounds: weights are fitted on the same rows they are scored on.
    """
    use = table.valid_scale if mask is None else table.valid_scale & mask
    signed = table.scaled_predictions - table.scaled_y[:, None]
    n = len(table.members)
    rows = []
    for code, dataset in enumerate(table.datasets):
        errors = signed[use & (table.dataset_codes == code)]
        moments = errors.T @ errors / len(errors)
        best = int(np.argmin(np.diag(moments)))
        best_mse = float(moments[best, best])
        free = np.linalg.solve(moments, np.ones(n))
        free = free / free.sum()
        simplex = _simplex_mse_weights(moments)
        equal = np.full(n, 1.0 / n)
        rows.append(
            {
                "dataset": dataset,
                "best_member": table.members[best],
                "best_member_mse": best_mse,
                "unconstrained_vs_best": float(free @ moments @ free) / best_mse,
                "simplex_vs_best": float(simplex @ moments @ simplex) / best_mse,
                "equal_vs_best": float(equal @ moments @ equal) / best_mse,
                **{f"simplex_w_{m}": float(w) for m, w in zip(table.members, simplex, strict=True)},
            }
        )
    return pd.DataFrame(rows)


def pairwise_combination_theory(
    table: CombinationTable, mask: np.ndarray | None = None
) -> pd.DataFrame:
    """Two-member Bates-Granger view per task and member pair.

    With second moments a = E[e_1^2] <= b = E[e_2^2] and c = E[e_1 e_2], the optimal
    sum-to-one combination has MSE (ab - c^2) / (a + b - 2c). In terms of the
    uncentred error correlation rho = c / sqrt(ab) and accuracy ratio k = sqrt(a/b) <= 1,
    its ratio to the better member is (1 - rho^2) / (1 + k^2 - 2 rho k), which is below
    one if and only if rho < k (with nonnegative weights). Reports rho, k and that ratio.
    """
    use = table.valid_scale if mask is None else table.valid_scale & mask
    signed = table.scaled_predictions - table.scaled_y[:, None]
    rows = []
    for code, dataset in enumerate(table.datasets):
        errors = signed[use & (table.dataset_codes == code)]
        moments = errors.T @ errors / len(errors)
        for i, first in enumerate(table.members):
            for j in range(i + 1, len(table.members)):
                a, b, c = moments[i, i], moments[j, j], moments[i, j]
                better, worse = (first, table.members[j]) if a <= b else (table.members[j], first)
                low, high = min(a, b), max(a, b)
                rho = c / np.sqrt(a * b)
                k = np.sqrt(low / high)
                rows.append(
                    {
                        "dataset": dataset,
                        "better_member": better,
                        "worse_member": worse,
                        "rho": float(rho),
                        "accuracy_ratio_k": float(k),
                        "optimal_vs_better": float((1 - rho**2) / (1 + k**2 - 2 * rho * k)),
                    }
                )
    return pd.DataFrame(rows)


def anchor_pair_theory(
    table: CombinationTable, anchor: str, mask: np.ndarray | None = None
) -> pd.DataFrame:
    """Each member paired with ``anchor``, per task: uncentred error correlation rho, error
    ratio sigma_member / sigma_anchor (above one: the member is worse), and the optimal
    two-member MSE relative to the anchor, min(1, (ab - c^2) / (a + b - 2c) / a), where
    a, b are the anchor's and member's second moments (nonnegative weights)."""
    use = table.valid_scale if mask is None else table.valid_scale & mask
    signed = table.scaled_predictions - table.scaled_y[:, None]
    base = table.members.index(anchor)
    rows = []
    for code, dataset in enumerate(table.datasets):
        errors = signed[use & (table.dataset_codes == code)]
        moments = errors.T @ errors / len(errors)
        a = moments[base, base]
        for j, member in enumerate(table.members):
            if j == base:
                continue
            b, c = moments[j, j], moments[base, j]
            weight = (a - c) / (a + b - 2 * c) if a + b - 2 * c > 0 else 0.0
            weight = min(max(weight, 0.0), 1.0)  # weight on the member
            mse = (1 - weight) ** 2 * a + weight**2 * b + 2 * weight * (1 - weight) * c
            rows.append(
                {
                    "dataset": dataset,
                    "anchor": anchor,
                    "member": member,
                    "rho": float(c / np.sqrt(a * b)),
                    "error_ratio": float(np.sqrt(b / a)),
                    "optimal_vs_anchor": float(mse / a),
                    "optimal_member_weight": float(weight),
                }
            )
    return pd.DataFrame(rows)


# --- granularity


def series_window_mase(table: CombinationTable) -> pd.DataFrame:
    """MASE of each member per (dataset, unique_id, window)."""
    valid = table.valid_scale
    errors = np.abs(table.scaled_predictions - table.scaled_y[:, None])[valid]
    codes, inverse = np.unique(table.series_window_codes[valid], return_inverse=True)
    counts = np.bincount(inverse).astype(float)
    first = np.flatnonzero(valid)[np.unique(inverse, return_index=True)[1]]
    out = table.frame.loc[first, ["dataset", "unique_id", "window"]].reset_index(drop=True)
    for column, member in enumerate(table.members):
        out[member] = np.bincount(inverse, weights=errors[:, column]) / counts
    return out


def winner_persistence(table: CombinationTable) -> pd.DataFrame:
    """P(same member wins a series in windows k and k+1) vs chance from marginal win shares."""
    scores = series_window_mase(table)
    members = list(table.members)
    scores["winner"] = scores.loc[:, members].to_numpy().argmin(axis=1)
    rows = []
    for dataset, frame in scores.groupby("dataset"):
        wide = frame.pivot(index="unique_id", columns="window", values="winner").sort_index(axis=1)
        same = []
        for window in wide.columns[:-1]:
            pair = wide.loc[:, [window, window + 1]].dropna()
            if len(pair):
                same.append(float((pair[window] == pair[window + 1]).mean()))
        shares = np.bincount(frame["winner"], minlength=len(members)) / len(frame)
        rows.append(
            {
                "dataset": dataset,
                "persistence": float(np.mean(same)),
                "chance": float(np.sum(shares**2)),
                "n_window_pairs": len(same),
                **{f"win_share_{m}": shares[i] for i, m in enumerate(members)},
            }
        )
    return pd.DataFrame(rows)


# --- data requirements (learning curve)


def task_mase_long(forecasts: pd.DataFrame, scales: pd.DataFrame) -> pd.DataFrame:
    """Panel MASE per (dataset, model) straight from long forecasts (valid scales only)."""
    scored = forecasts.loc[
        :, ["dataset", "model", "unique_id", "window", "y_true", "y_pred"]
    ].merge(
        scales.loc[:, ["dataset", "window", "unique_id", "mase_scale"]].astype({"unique_id": str}),
        on=["dataset", "window", "unique_id"],
        how="left",
        validate="many_to_one",
    )
    valid = np.isfinite(scored["mase_scale"]) & (scored["mase_scale"] > 0)
    scored = scored[valid]
    scored = scored.assign(error=(scored["y_pred"] - scored["y_true"]).abs() / scored["mase_scale"])
    return (
        scored.groupby(["dataset", "model"], as_index=False)["error"]
        .mean()
        .rename(columns={"error": "mase"})
    )


def learning_curve(
    table: CombinationTable,
    combiners: Callable[[], Sequence[Combiner]],
    reference_forecasts: pd.DataFrame,
    scales: pd.DataFrame,
    *,
    past_windows: Sequence[int | None],
    baseline: str,
) -> pd.DataFrame:
    """Aggregate relative MASE of each combiner when fitted on the last L past windows.

    ``None`` means all past windows. Every L is scored on the same windows: those with at
    least max(L) past windows. ``reference_forecasts`` (long, e.g. members and baseline)
    are scored on the same windows.
    """
    finite = [value for value in past_windows if value is not None]
    common = RollingProtocol(min_past_windows=max(finite)).evaluation_mask(table)
    pairs = table.frame.loc[common, ["dataset", "window"]].drop_duplicates()
    reference = reference_forecasts.merge(pairs, on=["dataset", "window"], how="inner")
    frames = [task_mase_long(reference, scales)]
    for value in past_windows:
        protocol = RollingProtocol(
            min_past_windows=1 if value is None else value, max_past_windows=value
        )
        for combiner in combiners():
            result = rolling_combine(table, combiner, protocol).forecasts
            result = result.merge(pairs, on=["dataset", "window"], how="inner")
            label = "all" if value is None else str(value)
            frames.append(task_mase_long(result.assign(model=f"{combiner.name}@L{label}"), scales))
    relative = relative_to_baseline(pd.concat(frames, ignore_index=True), baseline)
    aggregate = aggregate_relative(relative)
    split = aggregate["model"].str.split("@L", n=1, expand=True)
    aggregate["method"] = split[0]
    aggregate["past_windows"] = split[1] if split.shape[1] > 1 else None
    return aggregate
