"""Statistical inference utilities for multi-seed RL trading experiments."""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats


def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return (0.0, 0.0)
    if len(arr) == 1 or float(np.std(arr)) == 0.0:
        v = float(arr[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return (lo, hi)


def one_sample_tests(values: Sequence[float], null_mean: float = 0.0) -> Dict[str, float]:
    """Two-sided one-sample t-test and Wilcoxon signed-rank test vs `null_mean`."""
    arr = np.asarray(values, dtype=np.float64)
    diff = arr - float(null_mean)
    n = len(diff)
    out: Dict[str, float] = {
        "n": n,
        "null": float(null_mean),
        "diff_mean": float(np.mean(diff)) if n > 0 else 0.0,
        "t_stat": 0.0,
        "t_p_two_sided": 1.0,
        "t_p_greater": 0.5,
        "wilcoxon_p_two_sided": 1.0,
        "pct_beats_null": float(np.mean(diff > 0.0) * 100.0) if n > 0 else 0.0,
        "cohens_d": 0.0,
    }
    if n < 2:
        return out
    std = float(np.std(diff, ddof=1))
    if std > 1e-12:
        t_res = stats.ttest_1samp(arr, popmean=null_mean, alternative="two-sided")
        t_gt = stats.ttest_1samp(arr, popmean=null_mean, alternative="greater")
        out["t_stat"] = float(t_res.statistic)
        out["t_p_two_sided"] = float(t_res.pvalue)
        out["t_p_greater"] = float(t_gt.pvalue)
        out["cohens_d"] = float(np.mean(diff) / std)
    elif float(np.mean(diff)) != 0.0:
        out["t_p_two_sided"] = 0.0
        out["t_p_greater"] = 0.0 if float(np.mean(diff)) > 0.0 else 1.0

    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) >= 5:
        try:
            w_res = stats.wilcoxon(nz, alternative="two-sided")
            out["wilcoxon_p_two_sided"] = float(w_res.pvalue)
        except ValueError:
            pass
    return out


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Compute Holm-Bonferroni step-down adjusted p-values (controls FWER)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def summarize_distribution(
    values: Sequence[float],
    n_boot: int = 10_000,
    seed: int = 0,
) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {
            "n": 0, "mean": 0.0, "std": 0.0, "median": 0.0,
            "q25": 0.0, "q75": 0.0, "min": 0.0, "max": 0.0,
            "ci95_lo": 0.0, "ci95_hi": 0.0, "pct_positive": 0.0,
        }
    ci_lo, ci_hi = bootstrap_mean_ci(arr, n_boot=n_boot, seed=seed)
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "pct_positive": float(np.mean(arr > 0.0) * 100.0),
    }


def summarize_seed_metrics(
    seed_aggs: Sequence[Dict[str, float]],
    baselines: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Summarize multi-seed metrics and run hypothesis tests against zero and baselines."""
    keys = [
        "cumulative_log_return",
        "total_return_pct",
        "cagr_pct",
        "sharpe",
        "sortino",
        "max_drawdown_pct",
        "trade_count",
        "avg_trades_per_asset",
        "win_rate_pct",
        "exposure_pct",
        "long_pct",
        "short_pct",
    ]
    summary = {}
    for k in keys:
        vals = [float(s[k]) for s in seed_aggs if k in s]
        summary[k] = summarize_distribution(vals)

    tests: Dict[str, object] = {}
    sharpes = [float(s["sharpe"]) for s in seed_aggs]
    lrs = [float(s["cumulative_log_return"]) for s in seed_aggs]
    tests["sharpe_vs_zero"] = one_sample_tests(sharpes, 0.0)
    tests["log_return_vs_zero"] = one_sample_tests(lrs, 0.0)

    if baselines:
        if "buy_and_hold" in baselines:
            bh_sh = baselines["buy_and_hold"]["aggregate"]["sharpe"]
            bh_lr = baselines["buy_and_hold"]["aggregate"]["cumulative_log_return"]
            tests["sharpe_vs_buy_and_hold"] = one_sample_tests(sharpes, bh_sh)
            tests["log_return_vs_buy_and_hold"] = one_sample_tests(lrs, bh_lr)
        if "momentum_20" in baselines:
            m_sh = baselines["momentum_20"]["aggregate"]["sharpe"]
            tests["sharpe_vs_momentum_20"] = one_sample_tests(sharpes, m_sh)
        if "random_matched" in baselines:
            rm_sh = baselines["random_matched"]["sharpe_mean"]
            rm_lr = baselines["random_matched"]["cumulative_log_return_mean"]
            tests["sharpe_vs_random_matched"] = one_sample_tests(sharpes, rm_sh)
            tests["log_return_vs_random_matched"] = one_sample_tests(lrs, rm_lr)
            # Two-sample Welch t-test against Monte Carlo matched-random distribution
            mc_sh = baselines["random_matched"].get("sharpes", [])
            if len(mc_sh) >= 2 and len(sharpes) >= 2:
                w = stats.ttest_ind(sharpes, mc_sh, equal_var=False)
                tests["sharpe_welch_vs_random_matched"] = {
                    "t_stat": float(w.statistic),
                    "p_two_sided": float(w.pvalue),
                }
        if "random_uniform" in baselines:
            ru_sh = baselines["random_uniform"]["sharpe_mean"]
            tests["sharpe_vs_random_uniform"] = one_sample_tests(sharpes, ru_sh)

    return {"metrics": summary, "tests": tests}
