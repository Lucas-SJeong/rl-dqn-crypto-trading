"""Comprehensive multi-seed, ablation, and expanding-window walk-forward study for TDQN.

Methodology safeguards:
  1. Zero look-ahead causal rolling z-score features; raw unscaled close prices for PnL/rewards.
  2. Strict chronological Train / Val / Test splits (no date overlap across any asset).
  3. Validation-only checkpoint selection (`best_val`); `final` checkpoint also recorded to
     diagnose validation selection overfitting.
  4. All 6 Binance assets including LRC/USDT (delisted 2026-04-01) to mitigate survivorship bias.
  5. Explicit 1-way friction (default 10 bps fee + 2 bps slippage = 12 bps/side), plus sensitivity
     at 0 bps and 5 bps/side.
  6. Baselines: Buy & Hold, Momentum(20), Momentum(60), Uniform Random (200 MC trials), and
     Turnover-Matched Random (200 MC trials).
  7. Statistical inference: 10,000-resample bootstrap 95% CI, one-sample t-test, Wilcoxon
     signed-rank, Welch two-sample t-test vs matched random, Cohen's d, and Holm-Bonferroni FWER.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

from src.agent import TDQNAgent
from src.config import DEFAULT_SYMBOLS, TDQNConfig
from src.data_preprocessing import (
    AssetArray,
    build_asset_arrays,
    download_or_load_raw,
    format_date_range,
    split_assets_chronologically,
)
from src.evaluator import (
    BacktestMetrics,
    eval_baselines_multi_asset,
    evaluate_agent_multi_asset,
)
from src.stats import holm_bonferroni, summarize_distribution, summarize_seed_metrics
from src.trainer import train_tdqn

ALL_SYMBOLS = list(DEFAULT_SYMBOLS)
ALT_SYMBOLS = [s for s in ALL_SYMBOLS if s != "BTC/USDT"]
FULL_SPAN_SYMBOLS = ["BTC/USDT", "ETH/USDT", "BNB/USDT", "XRP/USDT", "SOL/USDT"]

TRAIN_END = "2023-07-01"
VAL_END = "2024-07-01"

# Expanding-window walk-forward folds (1-year val immediately preceding each 1-year test)
WF_FOLDS = [
    {"name": "2023", "train_end": "2022-01-01", "val_end": "2023-01-01", "test_end": "2024-01-01"},
    {"name": "2024", "train_end": "2023-01-01", "val_end": "2024-01-01", "test_end": "2025-01-01"},
    {"name": "2025", "train_end": "2024-01-01", "val_end": "2025-01-01", "test_end": "2026-01-01"},
    {"name": "2026", "train_end": "2025-01-01", "val_end": "2026-01-01", "test_end": None},
]

# Pre-registered base configs (chosen prior to running any test-set evaluation)
BASE_CFG_1D = dict(
    timeframe="1d",
    norm_window=180,
    num_envs=32,
    episode_len=256,
    total_env_steps=160_000,
    eval_every=10_000,
    batch_size=256,
    updates_per_step=2,
    start_replay=2000,
    max_replay=100_000,
    hidden_units=128,
    dueling=True,
    double_dqn=True,
    layer_norm=True,
    dropout=0.0,
    alpha=3e-4,
    weight_decay=1e-4,
    gamma=0.99,
    n_step_td=3,
    tau=0.005,
    reward_mode="dense",
    reward_scale=20.0,
    epsilon_start=1.0,
    epsilon_min=0.05,
    epsilon_decay_steps=80_000,
    fee_rate=0.001,
    slippage_rate=0.0002,
    allow_short=True,
    min_val_trades=6,
    eval_policy="greedy",
    trade_threshold=0.0,
)

BASE_CFG_4H = dict(
    timeframe="4h",
    norm_window=360,
    num_envs=32,
    episode_len=512,
    total_env_steps=200_000,
    eval_every=20_000,
    batch_size=256,
    updates_per_step=2,
    start_replay=4000,
    max_replay=150_000,
    hidden_units=128,
    dueling=True,
    double_dqn=True,
    layer_norm=True,
    dropout=0.0,
    alpha=3e-4,
    weight_decay=1e-4,
    gamma=0.99,
    n_step_td=3,
    tau=0.005,
    reward_mode="dense",
    reward_scale=30.0,
    epsilon_start=1.0,
    epsilon_min=0.05,
    epsilon_decay_steps=100_000,
    fee_rate=0.001,
    slippage_rate=0.0002,
    allow_short=True,
    min_val_trades=15,
    eval_policy="greedy",
    trade_threshold=0.0,
)

# Worker-local cache to avoid reloading/recomputing indicators repeatedly
_WORKER_ASSETS: Dict[Tuple[str, int], Dict[str, AssetArray]] = {}


def _get_worker_assets(raw_dir: str, timeframe: str, norm_window: int) -> Dict[str, AssetArray]:
    key = (timeframe, norm_window)
    if key not in _WORKER_ASSETS:
        torch.set_num_threads(2)
        raw = download_or_load_raw(ALL_SYMBOLS, timeframe=timeframe, raw_dir=raw_dir)
        _WORKER_ASSETS[key] = build_asset_arrays(raw, norm_window=norm_window)
    return _WORKER_ASSETS[key]


def _downsample_curve(
    m: BacktestMetrics, stride: int
) -> Dict[str, Any]:
    eq = m.equity_curve[::stride]
    ts = m.timestamps[::stride]
    if len(m.equity_curve) > 0 and (len(m.equity_curve) - 1) % stride != 0:
        eq = np.append(eq, m.equity_curve[-1])
        ts = np.append(ts, m.timestamps[-1])
    return {
        "timestamps": ts.astype(np.int64).tolist(),
        "equity": [round(float(v), 5) for v in eq],
    }


def _run_single_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Train one seed in a worker process and evaluate cleanly."""
    raw_dir = job["raw_dir"]
    cfg_kwargs = dict(job["cfg"])
    cfg_kwargs["symbols"] = tuple(cfg_kwargs.get("symbols", ALL_SYMBOLS))
    cfg = TDQNConfig(**cfg_kwargs)

    assets = _get_worker_assets(raw_dir, cfg.timeframe, cfg.norm_window)
    train_a, val_a, test_a = split_assets_chronologically(
        assets,
        train_end=job["train_end"],
        val_end=job["val_end"],
        test_end=job.get("test_end"),
        train_symbols=job.get("train_symbols"),
        eval_symbols=job.get("eval_symbols"),
    )

    res = train_tdqn(train_a, val_a, cfg, save_best_path=job.get("save_path"), verbose=False)

    # Evaluate best_val checkpoint on val & test
    val_ev = evaluate_agent_multi_asset(res.agent, val_a, timeframe=cfg.timeframe)
    test_ev = evaluate_agent_multi_asset(res.agent, test_a, timeframe=cfg.timeframe)

    out: Dict[str, Any] = {
        "job_id": job["job_id"],
        "seed": cfg.seed,
        "elapsed_sec": round(res.elapsed_sec, 2),
        "best_step": res.best_step,
        "best_val_sharpe": res.best_val_score,
        "val_agg": val_ev["aggregate"],
        "test_agg": test_ev["aggregate"],
        "test_per_asset": {k: v.to_summary_dict() for k, v in test_ev["per_asset"].items()},
    }

    if job.get("record_final", False) and res.final_state_dict is not None:
        res.agent.load_state_dict_cpu(res.final_state_dict)
        fin_ev = evaluate_agent_multi_asset(res.agent, test_a, timeframe=cfg.timeframe)
        out["final_test_agg"] = fin_ev["aggregate"]
        # Restore best_val for any further checks
        if res.best_state_dict is not None:
            res.agent.load_state_dict_cpu(res.best_state_dict)

    if job.get("cost_sweep"):
        cs_out = {}
        for c in job["cost_sweep"]:
            ev_c = evaluate_agent_multi_asset(res.agent, test_a, cost_rate=c, timeframe=cfg.timeframe)
            cs_out[f"{c*1e4:.0f}bps"] = ev_c["aggregate"]
        out["cost_sweep"] = cs_out

    if job.get("threshold_sweep"):
        ts_val = {}
        ts_test = {}
        for th in job["threshold_sweep"]:
            pol = "greedy" if th <= 0.0 else "softmax"
            key = "greedy" if th <= 0.0 else f"{th:.2f}"
            ev_v = evaluate_agent_multi_asset(
                res.agent, val_a, policy=pol, threshold=th, timeframe=cfg.timeframe
            )
            ev_t = evaluate_agent_multi_asset(
                res.agent, test_a, policy=pol, threshold=th, timeframe=cfg.timeframe
            )
            ts_val[key] = ev_v["aggregate"]
            ts_test[key] = ev_t["aggregate"]
        out["threshold_sweep_val"] = ts_val
        out["threshold_sweep_test"] = ts_test

    # Also record raw BTC curves for buy & hold / momentum overlay in Phase 2
    if job.get("record_curves", False):
        stride = 1 if cfg.timeframe == "1d" else 6
        out["curves"] = {
            k: _downsample_curve(v, stride=stride) for k, v in test_ev["per_asset"].items()
        }

    return out


def _execute_jobs(jobs: List[Dict[str, Any]], workers: int, label: str) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    n = len(jobs)
    if workers <= 1 or n <= 1:
        for i, j in enumerate(jobs, 1):
            r = _run_single_job(j)
            results.append(r)
            print(
                f"  [{label}] {i:2d}/{n} seed={r['seed']:2d} ({r['elapsed_sec']:.1f}s) "
                f"val_sh={r['val_agg']['sharpe']:+.3f} test_sh={r['test_agg']['sharpe']:+.3f} "
                f"test_lr={r['test_agg']['cumulative_log_return']:+.4f} tr={r['test_agg']['trade_count']}",
                flush=True,
            )
    else:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futs = {ex.submit(_run_single_job, j): j for j in jobs}
            done_cnt = 0
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                done_cnt += 1
                print(
                    f"  [{label}] {done_cnt:2d}/{n} seed={r['seed']:2d} ({r['elapsed_sec']:.1f}s) "
                    f"val_sh={r['val_agg']['sharpe']:+.3f} test_sh={r['test_agg']['sharpe']:+.3f} "
                    f"test_lr={r['test_agg']['cumulative_log_return']:+.4f} tr={r['test_agg']['trade_count']}",
                    flush=True,
                )
    results.sort(key=lambda x: x["seed"])
    print(f"[{label}] finished {n} runs in {time.perf_counter()-t0:.1f}s", flush=True)
    return results


def _matched_p_trade(avg_trades_per_asset: float, avg_bars: float) -> float:
    if avg_bars <= 1.0 or avg_trades_per_asset <= 0.0:
        return 0.005
    return float(min(0.65, max(0.002, 2.0 * avg_trades_per_asset / avg_bars)))


def _strip_mc_arrays(baselines: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in baselines.items():
        if isinstance(v, dict) and "sharpes" in v:
            out[k] = {sk: sv for sk, sv in v.items() if sk not in ("sharpes", "log_returns")}
        else:
            out[k] = v
    return out


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def run_ablation_phase(raw_dir: str, out_dir: Path, workers: int, device: str, n_seeds: int = 8) -> Dict[str, Any]:
    """4-axis hyperparameter + architecture ablation on 1d multi-asset (val for ranking, test reported separately)."""
    print("\n================ PHASE 1: MULTI-SEED ABLATION (1d) ================", flush=True)
    raw = download_or_load_raw(ALL_SYMBOLS, timeframe="1d", raw_dir=raw_dir)
    assets = build_asset_arrays(raw, norm_window=BASE_CFG_1D["norm_window"])
    _, val_a, test_a = split_assets_chronologically(assets, train_end=TRAIN_END, val_end=VAL_END)
    seeds = list(range(100, 100 + n_seeds))

    base_val = eval_baselines_multi_asset(val_a, cost_rate=0.0012, timeframe="1d", n_random_trials=100)
    base_test = eval_baselines_multi_asset(test_a, cost_rate=0.0012, timeframe="1d", n_random_trials=100)

    def _run_group(group_name: str, overrides: Dict[str, Any], threshold_sweep=None) -> Dict[str, Any]:
        jobs = []
        for s in seeds:
            c = dict(BASE_CFG_1D)
            c.update(overrides)
            c["seed"] = s
            c["device"] = device
            jobs.append({
                "job_id": f"{group_name}_s{s}",
                "raw_dir": raw_dir,
                "cfg": c,
                "train_end": TRAIN_END,
                "val_end": VAL_END,
                "threshold_sweep": threshold_sweep,
            })
        res = _execute_jobs(jobs, workers=workers, label=f"abl/{group_name}")
        val_sum = summarize_seed_metrics([r["val_agg"] for r in res], base_val)
        test_sum = summarize_seed_metrics([r["test_agg"] for r in res], base_test)
        entry: Dict[str, Any] = {
            "overrides": overrides,
            "val": val_sum,
            "test": test_sum,
            "val_sharpes": [r["val_agg"]["sharpe"] for r in res],
            "test_sharpes": [r["test_agg"]["sharpe"] for r in res],
            "test_log_returns": [r["test_agg"]["cumulative_log_return"] for r in res],
            "test_trades": [r["test_agg"]["trade_count"] for r in res],
        }
        if threshold_sweep is not None:
            th_summary = {}
            for th in threshold_sweep:
                key = "greedy" if th <= 0.0 else f"{th:.2f}"
                th_summary[key] = {
                    "threshold": th,
                    "val": summarize_seed_metrics([r["threshold_sweep_val"][key] for r in res], base_val)["metrics"],
                    "test": summarize_seed_metrics([r["threshold_sweep_test"][key] for r in res], base_test)["metrics"],
                }
            entry["threshold_sweep"] = th_summary
        return entry

    sweeps: Dict[str, Dict[str, Any]] = {}

    # 1. Learning rate (alpha)
    lrs = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3]
    sweeps["learning_rate"] = {}
    for lr in lrs:
        k = f"{lr:.0e}"
        th_sw = [0.0, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75] if lr == 3e-4 else None
        sweeps["learning_rate"][k] = _run_group(f"lr_{k}", {"alpha": lr}, threshold_sweep=th_sw)

    # Extract softmax threshold sweep from the base 3e-4 trained models
    sweeps["softmax_threshold"] = sweeps["learning_rate"]["3e-04"].pop("threshold_sweep")

    # 2. Batch size
    sweeps["batch_size"] = {}
    for bs in [64, 128, 256, 512]:
        if bs == 256:
            sweeps["batch_size"]["256"] = copy.deepcopy(sweeps["learning_rate"]["3e-04"])
        else:
            sweeps["batch_size"][str(bs)] = _run_group(f"bs_{bs}", {"batch_size": bs})

    # 3. Exploration schedule (multiplicative epsilon_decay, matching original axis)
    sweeps["epsilon_decay"] = {}
    for dec in [0.99998, 0.99995, 0.9999, 0.9998, 0.9995]:
        sweeps["epsilon_decay"][str(dec)] = _run_group(
            f"eps_{dec}", {"epsilon_decay_steps": 0, "epsilon_decay": dec}
        )

    # 4. Architecture & RL design ablation
    sweeps["architecture"] = {
        "plain_dqn": _run_group("plain_dqn", {"double_dqn": False, "dueling": False, "layer_norm": False}),
        "double_dqn": _run_group("double_dqn", {"double_dqn": True, "dueling": False, "layer_norm": True}),
        "double_dueling": copy.deepcopy(sweeps["learning_rate"]["3e-04"]),
        "n_step_1": _run_group("n_step_1", {"n_step_td": 1}),
        "n_step_5": _run_group("n_step_5", {"n_step_td": 5}),
        "n_step_10": _run_group("n_step_10", {"n_step_td": 10}),
        "sparse_reward": _run_group("sparse_reward", {"reward_mode": "sparse"}),
        "dropout_0.1": _run_group("dropout_0.1", {"dropout": 0.1}),
    }

    # Holm-Bonferroni FWER correction across all test Sharpe vs 0 p-values within each sweep
    for sname, sdict in sweeps.items():
        if sname == "softmax_threshold":
            continue
        keys = list(sdict.keys())
        p_vals = [sdict[k]["test"]["tests"]["sharpe_vs_zero"]["t_p_two_sided"] for k in keys]
        adj = holm_bonferroni(p_vals)
        for k, ap in zip(keys, adj):
            sdict[k]["test"]["tests"]["sharpe_vs_zero_holm_p"] = ap

    result = {
        "n_seeds": n_seeds,
        "timeframe": "1d",
        "train_end": TRAIN_END,
        "val_end": VAL_END,
        "baselines_val": _strip_mc_arrays(base_val),
        "baselines_test": _strip_mc_arrays(base_test),
        "sweeps": sweeps,
    }
    _save_json(out_dir / "phase1_ablation.json", result)
    return result


def run_primary_phase(
    raw_dir: str,
    out_dir: Path,
    workers: int,
    device: str,
    n_seeds_1d: int = 15,
    n_seeds_4h: int = 12,
    ablation_res: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Primary multi-seed held-out OOS evaluation across 1d/4h, multi-asset & cross-asset (BTC)."""
    print("\n================ PHASE 2: PRIMARY MULTI-SEED OOS ================", flush=True)

    # Check whether validation in Phase 1 chose a strictly different Softmax threshold
    # (keep core pre-registered config, and report val-selected Softmax threshold alongside greedy!)
    val_best_th = 0.0
    if ablation_res and "softmax_threshold" in ablation_res["sweeps"]:
        best_sh = -float("inf")
        for k, v in ablation_res["sweeps"]["softmax_threshold"].items():
            if v["val"]["trade_count"]["mean"] >= 10 and v["val"]["sharpe"]["mean"] > best_sh:
                best_sh = v["val"]["sharpe"]["mean"]
                val_best_th = float(v["threshold"])
        print(f"  [Info] Val-best Softmax threshold from Phase 1: {val_best_th:.2f} (val Sharpe={best_sh:+.3f})", flush=True)

    specs = [
        ("1d_multi_ls", BASE_CFG_1D, ALL_SYMBOLS, ALL_SYMBOLS, True, n_seeds_1d, True),
        ("1d_multi_lo", BASE_CFG_1D, ALL_SYMBOLS, ALL_SYMBOLS, False, 10, False),
        ("1d_cross_btc", BASE_CFG_1D, ALT_SYMBOLS, ["BTC/USDT"], True, n_seeds_1d, True),
        ("4h_multi_ls", BASE_CFG_4H, ALL_SYMBOLS, ALL_SYMBOLS, True, n_seeds_4h, True),
        ("4h_multi_lo", BASE_CFG_4H, ALL_SYMBOLS, ALL_SYMBOLS, False, 10, False),
        ("4h_cross_btc", BASE_CFG_4H, ALT_SYMBOLS, ["BTC/USDT"], True, n_seeds_4h, True),
    ]

    all_out: Dict[str, Any] = {"val_best_softmax_threshold": val_best_th, "experiments": {}}
    cost_sweep = [0.0, 0.0005, 0.0012]
    th_sweep = [0.0, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    if val_best_th > 0.0 and val_best_th not in th_sweep:
        th_sweep.append(val_best_th)
        th_sweep.sort()

    for name, base_cfg, tr_syms, ev_syms, allow_short, n_seeds, save_curves in specs:
        tf = base_cfg["timeframe"]
        nw = base_cfg["norm_window"]
        raw = download_or_load_raw(ALL_SYMBOLS, timeframe=tf, raw_dir=raw_dir)
        assets = build_asset_arrays(raw, norm_window=nw)
        tr_a, va_a, te_a = split_assets_chronologically(
            assets, train_end=TRAIN_END, val_end=VAL_END,
            train_symbols=tr_syms, eval_symbols=ev_syms,
        )
        print(
            f"\n--- {name} ({tf}, allow_short={allow_short}, seeds={n_seeds}) | "
            f"train={sum(len(a) for a in tr_a)} val={sum(len(a) for a in va_a)} test={sum(len(a) for a in te_a)} ---",
            flush=True,
        )

        seeds = list(range(1, n_seeds + 1))
        jobs = []
        for s in seeds:
            c = dict(base_cfg)
            c["allow_short"] = allow_short
            c["seed"] = s
            c["device"] = device
            if len(ev_syms) == 1:
                c["min_val_trades"] = 2 if tf == "1d" else 5
            save_p = str(out_dir / "runs" / f"{name}_seed{s}.pt") if s == 1 else None
            jobs.append({
                "job_id": f"{name}_s{s}",
                "raw_dir": raw_dir,
                "cfg": c,
                "train_end": TRAIN_END,
                "val_end": VAL_END,
                "train_symbols": tr_syms,
                "eval_symbols": ev_syms,
                "record_final": True,
                "cost_sweep": cost_sweep,
                "threshold_sweep": th_sweep if name in ("1d_multi_ls", "4h_multi_ls", "1d_cross_btc", "4h_cross_btc") else None,
                "record_curves": save_curves,
                "save_path": save_p,
            })

        runs = _execute_jobs(jobs, workers=workers, label=name)
        avg_tr = float(np.mean([r["test_agg"]["avg_trades_per_asset"] for r in runs]))
        avg_bars = float(np.mean([len(a) for a in te_a]))
        p_match = _matched_p_trade(avg_tr, avg_bars)

        base_test = eval_baselines_multi_asset(
            te_a, cost_rate=0.0012, allow_short=allow_short, timeframe=tf,
            matched_p_trade=p_match, n_random_trials=200, seed=700,
        )
        best_sum = summarize_seed_metrics([r["test_agg"] for r in runs], base_test)
        final_sum = summarize_seed_metrics([r["final_test_agg"] for r in runs], base_test)

        # Cost sensitivity summary
        cost_sum = {}
        for c in cost_sweep:
            ck = f"{c*1e4:.0f}bps"
            b_c = eval_baselines_multi_asset(
                te_a, cost_rate=c, allow_short=allow_short, timeframe=tf,
                matched_p_trade=p_match, n_random_trials=200, seed=700,
            )
            cost_sum[ck] = {
                "tdqn": summarize_seed_metrics([r["cost_sweep"][ck] for r in runs], b_c)["metrics"],
                "tests": summarize_seed_metrics([r["cost_sweep"][ck] for r in runs], b_c)["tests"],
                "buy_and_hold": b_c["buy_and_hold"]["aggregate"],
                "momentum_20": b_c["momentum_20"]["aggregate"],
                "random_matched": _strip_mc_arrays(b_c)["random_matched"],
            }

        # Per-asset breakdown across seeds
        per_asset_sum = {}
        for sym in ev_syms:
            vals = [r["test_per_asset"][sym] for r in runs if sym in r["test_per_asset"]]
            if vals:
                per_asset_sum[sym] = {
                    "n_bars": vals[0]["n_bars"],
                    "start_date": vals[0]["start_date"],
                    "end_date": vals[0]["end_date"],
                    "sharpe": summarize_distribution([v["sharpe"] for v in vals]),
                    "cumulative_log_return": summarize_distribution([v["cumulative_log_return"] for v in vals]),
                    "total_return_pct": summarize_distribution([v["total_return_pct"] for v in vals]),
                    "max_drawdown_pct": summarize_distribution([v["max_drawdown_pct"] for v in vals]),
                    "trade_count": summarize_distribution([v["trade_count"] for v in vals]),
                    "buy_and_hold": base_test["buy_and_hold"]["per_asset"].get(sym),
                }

        # Threshold sweep summary
        th_sum = None
        if runs[0].get("threshold_sweep_test") is not None:
            th_sum = {}
            for th in th_sweep:
                key = "greedy" if th <= 0.0 else f"{th:.2f}"
                th_sum[key] = {
                    "threshold": th,
                    "val": summarize_seed_metrics([r["threshold_sweep_val"][key] for r in runs])["metrics"],
                    "test": summarize_seed_metrics([r["threshold_sweep_test"][key] for r in runs], base_test)["metrics"],
                    "test_vs_zero_p": summarize_seed_metrics([r["threshold_sweep_test"][key] for r in runs])["tests"]["sharpe_vs_zero"]["t_p_two_sided"],
                }

        # Equal-weight & BTC equity curves (only full-span aligned timestamps for plotting)
        curve_bundle = None
        if save_curves:
            btc_curves = [r["curves"]["BTC/USDT"] for r in runs if "BTC/USDT" in r.get("curves", {})]
            if btc_curves:
                btc_mat = np.asarray([c["equity"] for c in btc_curves], dtype=np.float64)
                curve_bundle = {
                    "timestamps": btc_curves[0]["timestamps"],
                    "btc_mean": [round(float(v), 5) for v in np.mean(btc_mat, axis=0)],
                    "btc_std": [round(float(v), 5) for v in np.std(btc_mat, axis=0, ddof=1)],
                    "btc_q25": [round(float(v), 5) for v in np.quantile(btc_mat, 0.25, axis=0)],
                    "btc_q75": [round(float(v), 5) for v in np.quantile(btc_mat, 0.75, axis=0)],
                }

        exp_rec = {
            "timeframe": tf,
            "train_symbols": tr_syms,
            "eval_symbols": ev_syms,
            "allow_short": allow_short,
            "n_seeds": n_seeds,
            "matched_p_trade": p_match,
            "test_dates": {a.symbol: list(format_date_range(a)) for a in te_a},
            "best_val_ckpt": best_sum,
            "final_ckpt": final_sum,
            "cost_sensitivity": cost_sum,
            "per_asset": per_asset_sum,
            "threshold_sweep": th_sum,
            "baselines": _strip_mc_arrays(base_test),
            "curves": curve_bundle,
            "seed_sharpes": [r["test_agg"]["sharpe"] for r in runs],
            "seed_log_returns": [r["test_agg"]["cumulative_log_return"] for r in runs],
            "seed_trades": [r["test_agg"]["trade_count"] for r in runs],
            "seed_best_steps": [r["best_step"] for r in runs],
        }
        all_out["experiments"][name] = exp_rec
        _save_json(out_dir / "phase2_primary.json", all_out)

    return all_out


def run_walkforward_phase(
    raw_dir: str, out_dir: Path, workers: int, device: str, n_seeds: int = 8
) -> Dict[str, Any]:
    """4-fold expanding-window walk-forward CV across 2023, 2024, 2025, 2026 (1d and 4h)."""
    print("\n================ PHASE 3: WALK-FORWARD CV ================", flush=True)
    out: Dict[str, Any] = {"n_seeds": n_seeds, "folds": WF_FOLDS, "results": {}}
    seeds = list(range(200, 200 + n_seeds))

    for tf, base_cfg in [("1d", BASE_CFG_1D), ("4h", BASE_CFG_4H)]:
        raw = download_or_load_raw(ALL_SYMBOLS, timeframe=tf, raw_dir=raw_dir)
        assets = build_asset_arrays(raw, norm_window=base_cfg["norm_window"])
        tf_res = {}
        for fold in WF_FOLDS:
            fname = fold["name"]
            _, _, te_a = split_assets_chronologically(
                assets, train_end=fold["train_end"], val_end=fold["val_end"], test_end=fold["test_end"]
            )
            jobs = []
            for s in seeds:
                c = dict(base_cfg)
                c["seed"] = s
                c["device"] = device
                jobs.append({
                    "job_id": f"wf_{tf}_{fname}_s{s}",
                    "raw_dir": raw_dir,
                    "cfg": c,
                    "train_end": fold["train_end"],
                    "val_end": fold["val_end"],
                    "test_end": fold["test_end"],
                })
            runs = _execute_jobs(jobs, workers=workers, label=f"wf/{tf}/{fname}")
            avg_tr = float(np.mean([r["test_agg"]["avg_trades_per_asset"] for r in runs]))
            avg_bars = float(np.mean([len(a) for a in te_a]))
            p_match = _matched_p_trade(avg_tr, avg_bars)
            base = eval_baselines_multi_asset(
                te_a, cost_rate=0.0012, allow_short=True, timeframe=tf,
                matched_p_trade=p_match, n_random_trials=100, seed=900,
            )
            tf_res[fname] = {
                "fold": fold,
                "n_test_assets": len(te_a),
                "total_test_bars": int(sum(len(a) for a in te_a)),
                "summary": summarize_seed_metrics([r["test_agg"] for r in runs], base),
                "baselines": _strip_mc_arrays(base),
                "seed_sharpes": [r["test_agg"]["sharpe"] for r in runs],
                "seed_log_returns": [r["test_agg"]["cumulative_log_return"] for r in runs],
            }
            out["results"][tf] = tf_res
            _save_json(out_dir / "phase3_walkforward.json", out)

        # Holm-Bonferroni across the 4 folds for each timeframe
        fkeys = [f["name"] for f in WF_FOLDS]
        ps = [tf_res[k]["summary"]["tests"]["sharpe_vs_zero"]["t_p_two_sided"] for k in fkeys]
        for k, ap in zip(fkeys, holm_bonferroni(ps)):
            tf_res[k]["summary"]["tests"]["sharpe_vs_zero_holm_p"] = ap
        out["results"][tf] = tf_res
        _save_json(out_dir / "phase3_walkforward.json", out)

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--phases", nargs="+", default=["ablation", "primary", "walkforward"])
    parser.add_argument("--abl-seeds", type=int, default=8)
    parser.add_argument("--seeds-1d", type=int, default=15)
    parser.add_argument("--seeds-4h", type=int, default=12)
    parser.add_argument("--wf-seeds", type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    abl_res = None
    if "ablation" in args.phases:
        abl_res = run_ablation_phase(args.raw_dir, out_dir, args.workers, args.device, n_seeds=args.abl_seeds)
    elif (out_dir / "phase1_ablation.json").exists():
        abl_res = json.loads((out_dir / "phase1_ablation.json").read_text(encoding="utf-8"))

    if "primary" in args.phases:
        run_primary_phase(
            args.raw_dir, out_dir, args.workers, args.device,
            n_seeds_1d=args.seeds_1d, n_seeds_4h=args.seeds_4h, ablation_res=abl_res,
        )

    if "walkforward" in args.phases:
        run_walkforward_phase(args.raw_dir, out_dir, args.workers, args.device, n_seeds=args.wf_seeds)

    print(f"\nALL REQUESTED PHASES DONE in {(time.perf_counter()-t_start)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
