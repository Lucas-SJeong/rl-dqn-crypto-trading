"""Generate GitHub dark/light theme-adaptive charts from results/phase*.json."""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.data_preprocessing import build_asset_arrays, download_or_load_raw, slice_asset_by_date
from src.evaluator import eval_buy_and_hold, eval_momentum_baseline

THEMES = {
    "dark": {
        "fig_bg": "#0d1117",
        "ax_bg": "#131922",
        "grid": "#21262d",
        "zero": "#484f58",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "spine": "#30363d",
        "blue": "#58a6ff",
        "teal": "#39d3b8",
        "amber": "#f0b429",
        "rose": "#f87171",
        "purple": "#bc8cff",
        "slate": "#6e7681",
        "bar_bg": "#1f3557",
    },
    "light": {
        "fig_bg": "#ffffff",
        "ax_bg": "#f6f8fa",
        "grid": "#d8dee4",
        "zero": "#8c959f",
        "text": "#1f2328",
        "muted": "#57606a",
        "spine": "#d0d7de",
        "blue": "#0969da",
        "teal": "#0d9488",
        "amber": "#b45309",
        "rose": "#cf222e",
        "purple": "#8250df",
        "slate": "#6e7781",
        "bar_bg": "#b6d4fe",
    },
}


def _style_ax(ax, th: Dict[str, str]) -> None:
    ax.set_facecolor(th["ax_bg"])
    ax.grid(True, linestyle="--", linewidth=0.6, color=th["grid"], alpha=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=th["muted"], labelsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(th["spine"])
    ax.xaxis.label.set_color(th["muted"])
    ax.yaxis.label.set_color(th["muted"])
    ax.title.set_color(th["text"])


def _get_btc_baselines(raw_dir: str, tf: str, norm_window: int, val_end: str = "2024-07-01"):
    raw = download_or_load_raw(["BTC/USDT"], timeframe=tf, raw_dir=raw_dir)
    a = build_asset_arrays(raw, norm_window=norm_window)["BTC/USDT"]
    te = slice_asset_by_date(a, start_date=val_end)
    bh = eval_buy_and_hold(te, cost_rate=0.0012, timeframe=tf)
    mom = eval_momentum_baseline(te, lookback=20, cost_rate=0.0012, allow_short=True, timeframe=tf)
    stride = 1 if tf == "1d" else 6

    def _ds(m):
        eq = m.equity_curve[::stride]
        ts = m.timestamps[::stride]
        if (len(m.equity_curve) - 1) % stride != 0:
            eq = np.append(eq, m.equity_curve[-1])
            ts = np.append(ts, m.timestamps[-1])
        return pd.to_datetime(ts, unit="ms", utc=True), eq

    return _ds(bh), _ds(mom)


def plot_primary(p2: Dict[str, Any], raw_dir: str, assets_dir: Path) -> None:
    exps = p2["experiments"]
    btc_1d_bh, btc_1d_mom = _get_btc_baselines(raw_dir, "1d", 180)
    btc_4h_bh, btc_4h_mom = _get_btc_baselines(raw_dir, "4h", 360)

    for mode, th in THEMES.items():
        fig, axes = plt.subplots(2, 2, figsize=(15, 9.2), facecolor=th["fig_bg"])
        fig.suptitle(
            "TDQN Held-Out Out-of-Sample Evaluation (2024-07 to 2026-12, 12 bps/side friction)",
            color=th["text"], fontsize=14.5, fontweight="bold", y=0.97,
        )

        # Panel 1 & 2: BTC equity curves (1d & 4h)
        for ax, tf, k_multi, k_cross, bh_pair, mom_pair, title in [
            (axes[0, 0], "1d", "1d_multi_ls", "1d_cross_btc", btc_1d_bh, btc_1d_mom, "1. BTC/USDT OOS Equity — Daily (1d)"),
            (axes[0, 1], "4h", "4h_multi_ls", "4h_cross_btc", btc_4h_bh, btc_4h_mom, "2. BTC/USDT OOS Equity — 4-Hour (4h)"),
        ]:
            _style_ax(ax, th)
            ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left", pad=10, color=th["text"])
            ax.axhline(1.0, color=th["zero"], linewidth=0.9, linestyle=":")
            ax.plot(bh_pair[0], bh_pair[1], color=th["amber"], linewidth=1.6, linestyle="--", label="Buy & Hold (BTC)")
            ax.plot(mom_pair[0], mom_pair[1], color=th["purple"], linewidth=1.3, alpha=0.85, label="Momentum(20) L/S")

            if k_multi in exps and exps[k_multi].get("curves"):
                c = exps[k_multi]["curves"]
                dt = pd.to_datetime(c["timestamps"], unit="ms", utc=True)
                n_s = exps[k_multi]["n_seeds"]
                ax.fill_between(dt, c["btc_q25"], c["btc_q75"], color=th["blue"], alpha=0.18, label="TDQN Multi-Asset IQR")
                ax.plot(dt, c["btc_mean"], color=th["blue"], linewidth=2.0, label=f"TDQN Multi-Asset (n={n_s} mean)")

            if k_cross in exps and exps[k_cross].get("curves"):
                c = exps[k_cross]["curves"]
                dt = pd.to_datetime(c["timestamps"], unit="ms", utc=True)
                n_s = exps[k_cross]["n_seeds"]
                ax.plot(dt, c["btc_mean"], color=th["teal"], linewidth=1.8, label=f"TDQN Cross-Asset BTC-unseen (n={n_s})")

            ax.set_ylabel("Equity Multiple (Start = 1.0)")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=5))
            ax.legend(facecolor=th["ax_bg"], edgecolor=th["spine"], labelcolor=th["text"], fontsize=8.0, loc="upper left")

        # Panel 3: Annualized Sharpe across all 6 configs
        ax = axes[1, 0]
        _style_ax(ax, th)
        ax.set_title("3. Annualized Sharpe Ratio Across Setups (Mean ± 95% CI)", fontsize=11.5, fontweight="bold", loc="left", pad=10, color=th["text"])
        order = [
            ("1d_multi_ls", "1d Multi\nL/S"),
            ("1d_multi_lo", "1d Multi\nLong-Only"),
            ("1d_cross_btc", "1d Cross\nBTC"),
            ("4h_multi_ls", "4h Multi\nL/S"),
            ("4h_multi_lo", "4h Multi\nLong-Only"),
            ("4h_cross_btc", "4h Cross\nBTC"),
        ]
        present = [(k, lbl) for k, lbl in order if k in exps]
        xs = np.arange(len(present))
        means, lo_err, hi_err, bh_vals, rm_vals = [], [], [], [], []
        rng = np.random.default_rng(0)
        for i, (k, _) in enumerate(present):
            sh = exps[k]["best_val_ckpt"]["metrics"]["sharpe"]
            means.append(sh["mean"])
            lo_err.append(max(0.0, sh["mean"] - sh["ci95_lo"]))
            hi_err.append(max(0.0, sh["ci95_hi"] - sh["mean"]))
            bh_vals.append(exps[k]["baselines"]["buy_and_hold"]["aggregate"]["sharpe"])
            rm_vals.append(exps[k]["baselines"]["random_matched"]["sharpe_mean"])
            pts = np.asarray(exps[k]["seed_sharpes"])
            jitter = rng.uniform(-0.14, 0.14, size=len(pts))
            ax.scatter(np.full_like(pts, i) + jitter, pts, s=18, color=th["blue"], alpha=0.45, zorder=3)

        ax.axhline(0.0, color=th["zero"], linewidth=1.0)
        ax.bar(xs, means, width=0.52, color=th["blue"], alpha=0.35, edgecolor=th["blue"], linewidth=1.2, label="TDQN (best val)")
        ax.errorbar(xs, means, yerr=[lo_err, hi_err], fmt="none", ecolor=th["text"], elinewidth=1.5, capsize=4, zorder=4)
        ax.scatter(xs - 0.14, bh_vals, marker="D", s=48, color=th["amber"], zorder=5, label="Buy & Hold")
        ax.scatter(xs + 0.14, rm_vals, marker="x", s=55, color=th["rose"], linewidths=2.0, zorder=5, label="Random (Matched)")
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in present], fontsize=8.5)
        ax.set_ylabel("Annualized Sharpe Ratio")
        ax.legend(facecolor=th["ax_bg"], edgecolor=th["spine"], labelcolor=th["text"], fontsize=8.0, loc="best")

        # Panel 4: Friction sensitivity (0, 5, 12 bps/side)
        ax = axes[1, 1]
        _style_ax(ax, th)
        ax.set_title("4. Transaction-Cost Sensitivity (Multi-Asset L/S)", fontsize=11.5, fontweight="bold", loc="left", pad=10, color=th["text"])
        costs = ["0bps", "5bps", "12bps"]
        c_labels = ["0 bps/side\n(Frictionless)", "5 bps/side\n(Futures/VIP)", "12 bps/side\n(Spot + Slip)"]
        cx = np.arange(len(costs))
        ax.axhline(0.0, color=th["zero"], linewidth=1.0)
        for k, col, lbl in [
            ("1d_multi_ls", th["blue"], "TDQN 1d (mean ± 95% CI)"),
            ("4h_multi_ls", th["teal"], "TDQN 4h (mean ± 95% CI)"),
        ]:
            if k not in exps:
                continue
            cs = exps[k]["cost_sensitivity"]
            ym = [cs[c]["tdqn"]["sharpe"]["mean"] for c in costs]
            ylo = [cs[c]["tdqn"]["sharpe"]["ci95_lo"] for c in costs]
            yhi = [cs[c]["tdqn"]["sharpe"]["ci95_hi"] for c in costs]
            ax.plot(cx, ym, marker="o", linewidth=2.1, color=col, label=lbl)
            ax.fill_between(cx, ylo, yhi, color=col, alpha=0.18)
        if "1d_multi_ls" in exps:
            cs = exps["1d_multi_ls"]["cost_sensitivity"]
            ax.plot(cx, [cs[c]["buy_and_hold"]["sharpe"] for c in costs], linestyle="--", marker="D", markersize=5, color=th["amber"], label="Buy & Hold (1d)")
            ax.plot(cx, [cs[c]["momentum_20"]["sharpe"] for c in costs], linestyle=":", marker="s", markersize=5, color=th["purple"], label="Momentum(20) (1d)")
        ax.set_xticks(cx)
        ax.set_xticklabels(c_labels, fontsize=8.8)
        ax.set_ylabel("Annualized Sharpe Ratio")
        ax.legend(facecolor=th["ax_bg"], edgecolor=th["spine"], labelcolor=th["text"], fontsize=8.0, loc="best")

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(assets_dir / f"primary-{mode}.png", dpi=150, facecolor=th["fig_bg"])
        plt.close(fig)


def plot_walkforward(p3: Dict[str, Any], assets_dir: Path) -> None:
    folds = [f["name"] for f in p3["folds"]]
    regimes = {"2023": "2023\n(BTC +155%)", "2024": "2024\n(BTC +112%)", "2025": "2025\n(BTC -7%)", "2026": "2026\n(BTC -50%)"}
    x = np.arange(len(folds))
    w = 0.20

    for mode, th in THEMES.items():
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), facecolor=th["fig_bg"])
        n_s = p3["n_seeds"]
        fig.suptitle(
            f"Expanding-Window Walk-Forward CV (n={n_s} seeds/fold, 6 assets, 12 bps/side)",
            color=th["text"], fontsize=14, fontweight="bold", y=0.98,
        )
        for ax, tf, title in [
            (axes[0], "1d", "1. Daily (1d) — Annualized Sharpe by Test Year"),
            (axes[1], "4h", "2. 4-Hour (4h) — Annualized Sharpe by Test Year"),
        ]:
            _style_ax(ax, th)
            ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left", pad=10, color=th["text"])
            ax.axhline(0.0, color=th["zero"], linewidth=1.0)
            res = p3["results"][tf]

            td_m = [res[f]["summary"]["metrics"]["sharpe"]["mean"] for f in folds]
            td_lo = [max(0.0, res[f]["summary"]["metrics"]["sharpe"]["mean"] - res[f]["summary"]["metrics"]["sharpe"]["ci95_lo"]) for f in folds]
            td_hi = [max(0.0, res[f]["summary"]["metrics"]["sharpe"]["ci95_hi"] - res[f]["summary"]["metrics"]["sharpe"]["mean"]) for f in folds]
            bh = [res[f]["baselines"]["buy_and_hold"]["aggregate"]["sharpe"] for f in folds]
            mom = [res[f]["baselines"]["momentum_20"]["aggregate"]["sharpe"] for f in folds]
            rm = [res[f]["baselines"]["random_matched"]["sharpe_mean"] for f in folds]

            ax.bar(x - 1.5 * w, td_m, width=w, color=th["blue"], label="TDQN (mean ± 95% CI)")
            ax.errorbar(x - 1.5 * w, td_m, yerr=[td_lo, td_hi], fmt="none", ecolor=th["text"], elinewidth=1.3, capsize=3)
            ax.bar(x - 0.5 * w, bh, width=w, color=th["amber"], alpha=0.85, label="Buy & Hold")
            ax.bar(x + 0.5 * w, mom, width=w, color=th["purple"], alpha=0.85, label="Momentum(20)")
            ax.bar(x + 1.5 * w, rm, width=w, color=th["rose"], alpha=0.80, label="Random (Matched)")
            ax.set_xticks(x)
            ax.set_xticklabels([regimes.get(f, f) for f in folds], fontsize=9)
            ax.set_ylabel("Annualized Sharpe Ratio")
            ax.legend(facecolor=th["ax_bg"], edgecolor=th["spine"], labelcolor=th["text"], fontsize=8.0, loc="best")

        plt.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(assets_dir / f"walkforward-{mode}.png", dpi=150, facecolor=th["fig_bg"])
        plt.close(fig)


def plot_ablation(p1: Dict[str, Any], assets_dir: Path) -> None:
    sw = p1["sweeps"]
    n_s = p1["n_seeds"]

    for mode, th in THEMES.items():
        # 2x2 hyperparameter ablation (directly mirroring original 4-axis plot, now with 95% CI)
        fig, axes = plt.subplots(2, 2, figsize=(15, 9.0), facecolor=th["fig_bg"])
        fig.suptitle(
            f"TDQN Multi-Seed Hyperparameter Ablation (1d, n={n_s} seeds/point, Mean ± 95% CI, 12 bps/side)",
            color=th["text"], fontsize=14, fontweight="bold", y=0.97,
        )

        # 1. Learning rate
        ax = axes[0, 0]
        _style_ax(ax, th)
        ax.set_title("1. Learning Rate (α)", fontsize=11.5, fontweight="bold", loc="left", pad=10, color=th["text"])
        ax.axhline(0.0, color=th["zero"], linewidth=0.9)
        keys = list(sw["learning_rate"].keys())
        xs = np.arange(len(keys))
        for split, col, lbl in [("val", th["teal"], "Validation (2023-07..2024-07)"), ("test", th["blue"], "Held-Out Test (2024-07..2026-12)")]:
            ym = [sw["learning_rate"][k][split]["metrics"]["sharpe"]["mean"] for k in keys]
            ylo = [sw["learning_rate"][k][split]["metrics"]["sharpe"]["ci95_lo"] for k in keys]
            yhi = [sw["learning_rate"][k][split]["metrics"]["sharpe"]["ci95_hi"] for k in keys]
            ax.plot(xs, ym, marker="o", linewidth=2.0, color=col, label=lbl)
            ax.fill_between(xs, ylo, yhi, color=col, alpha=0.16)
        ax.set_xticks(xs)
        ax.set_xticklabels(keys)
        ax.set_xlabel("AdamW Learning Rate (α)")
        ax.set_ylabel("Annualized Sharpe Ratio")
        ax.legend(facecolor=th["ax_bg"], edgecolor=th["spine"], labelcolor=th["text"], fontsize=8.0)

        # 2. Batch size
        ax = axes[0, 1]
        _style_ax(ax, th)
        ax.set_title("2. Experience Replay Batch Size", fontsize=11.5, fontweight="bold", loc="left", pad=10, color=th["text"])
        ax.axhline(0.0, color=th["zero"], linewidth=0.9)
        keys = list(sw["batch_size"].keys())
        xs = np.arange(len(keys))
        for split, col, lbl in [("val", th["teal"], "Validation"), ("test", th["blue"], "Held-Out Test")]:
            ym = [sw["batch_size"][k][split]["metrics"]["sharpe"]["mean"] for k in keys]
            ylo = [sw["batch_size"][k][split]["metrics"]["sharpe"]["ci95_lo"] for k in keys]
            yhi = [sw["batch_size"][k][split]["metrics"]["sharpe"]["ci95_hi"] for k in keys]
            ax.plot(xs, ym, marker="o", linewidth=2.0, color=col, label=lbl)
            ax.fill_between(xs, ylo, yhi, color=col, alpha=0.16)
        ax.set_xticks(xs)
        ax.set_xticklabels(keys)
        ax.set_xlabel("Mini-Batch Size")
        ax.set_ylabel("Annualized Sharpe Ratio")
        ax.legend(facecolor=th["ax_bg"], edgecolor=th["spine"], labelcolor=th["text"], fontsize=8.0)

        # 3. Softmax confidence threshold + trade count
        ax = axes[1, 0]
        _style_ax(ax, th)
        ax.set_title("3. Masked Softmax Confidence Threshold (θ)", fontsize=11.5, fontweight="bold", loc="left", pad=10, color=th["text"])
        ax.axhline(0.0, color=th["zero"], linewidth=0.9)
        keys = list(sw["softmax_threshold"].keys())
        xs = np.arange(len(keys))
        ax2 = ax.twinx()
        ax2.set_facecolor(th["ax_bg"])
        ax2.patch.set_visible(True)
        ax2.grid(False)
        trades = [sw["softmax_threshold"][k]["test"]["trade_count"]["mean"] for k in keys]
        ax2.bar(xs, trades, width=0.45, color=th["bar_bg"], alpha=0.65, zorder=1, label="Test Trades")
        ax2.set_ylabel("Mean Total Test Trades (6 assets)", color=th["muted"], fontsize=9)
        ax2.tick_params(colors=th["muted"], labelsize=8.5)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_color(th["spine"])
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        for split, col, lbl in [("val", th["teal"], "Validation Sharpe"), ("test", th["blue"], "Test Sharpe")]:
            ym = [sw["softmax_threshold"][k][split]["sharpe"]["mean"] for k in keys]
            ylo = [sw["softmax_threshold"][k][split]["sharpe"]["ci95_lo"] for k in keys]
            yhi = [sw["softmax_threshold"][k][split]["sharpe"]["ci95_hi"] for k in keys]
            ax.plot(xs, ym, marker="o", linewidth=2.0, color=col, label=lbl, zorder=4)
            ax.fill_between(xs, ylo, yhi, color=col, alpha=0.14, zorder=3)
        ax.set_xticks(xs)
        ax.set_xticklabels(keys, fontsize=8.2, rotation=20)
        ax.set_xlabel("Softmax Threshold (θ)")
        ax.set_ylabel("Annualized Sharpe Ratio")
        ax.legend(facecolor=th["ax_bg"], edgecolor=th["spine"], labelcolor=th["text"], fontsize=8.0, loc="upper right")

        # 4. Epsilon decay rate
        ax = axes[1, 1]
        _style_ax(ax, th)
        ax.set_title("4. Epsilon Decay Rate (per-transition)", fontsize=11.5, fontweight="bold", loc="left", pad=10, color=th["text"])
        ax.axhline(0.0, color=th["zero"], linewidth=0.9)
        keys = list(sw["epsilon_decay"].keys())
        xs = np.arange(len(keys))
        for split, col, lbl in [("val", th["teal"], "Validation"), ("test", th["blue"], "Held-Out Test")]:
            ym = [sw["epsilon_decay"][k][split]["metrics"]["sharpe"]["mean"] for k in keys]
            ylo = [sw["epsilon_decay"][k][split]["metrics"]["sharpe"]["ci95_lo"] for k in keys]
            yhi = [sw["epsilon_decay"][k][split]["metrics"]["sharpe"]["ci95_hi"] for k in keys]
            ax.plot(xs, ym, marker="o", linewidth=2.0, color=col, label=lbl)
            ax.fill_between(xs, ylo, yhi, color=col, alpha=0.16)
        ax.set_xticks(xs)
        ax.set_xticklabels(keys, fontsize=8.5)
        ax.set_xlabel("Multiplicative ε-Decay Factor")
        ax.set_ylabel("Annualized Sharpe Ratio")
        ax.legend(facecolor=th["ax_bg"], edgecolor=th["spine"], labelcolor=th["text"], fontsize=8.0)

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(assets_dir / f"ablation-{mode}.png", dpi=150, facecolor=th["fig_bg"])
        plt.close(fig)

        # Architecture & RL design ablation bar chart
        if "architecture" in sw:
            fig, ax = plt.subplots(figsize=(12, 4.8), facecolor=th["fig_bg"])
            _style_ax(ax, th)
            ax.set_title(
                f"Architecture & RL Component Ablation (1d, n={n_s} seeds, Mean Sharpe ± 95% CI)",
                fontsize=12.5, fontweight="bold", loc="left", pad=12, color=th["text"],
            )
            labels_map = {
                "plain_dqn": "Plain DQN\n(no LN/Dbl/Duel)",
                "double_dqn": "Double DQN\n(+LN)",
                "double_dueling": "Double Dueling\n(Base, n=3)",
                "n_step_1": "n-step = 1",
                "n_step_5": "n-step = 5",
                "n_step_10": "n-step = 10",
                "sparse_reward": "Sparse Reward",
                "dropout_0.1": "Dropout = 0.1",
            }
            keys = [k for k in labels_map if k in sw["architecture"]]
            xs = np.arange(len(keys))
            w = 0.36
            ax.axhline(0.0, color=th["zero"], linewidth=1.0)
            for off, split, col, lbl in [(-w / 2, "val", th["teal"], "Validation"), (w / 2, "test", th["blue"], "Held-Out Test")]:
                ym = [sw["architecture"][k][split]["metrics"]["sharpe"]["mean"] for k in keys]
                ylo = [max(0.0, sw["architecture"][k][split]["metrics"]["sharpe"]["mean"] - sw["architecture"][k][split]["metrics"]["sharpe"]["ci95_lo"]) for k in keys]
                yhi = [max(0.0, sw["architecture"][k][split]["metrics"]["sharpe"]["ci95_hi"] - sw["architecture"][k][split]["metrics"]["sharpe"]["mean"]) for k in keys]
                ax.bar(xs + off, ym, width=w, color=col, alpha=0.80, label=lbl)
                ax.errorbar(xs + off, ym, yerr=[ylo, yhi], fmt="none", ecolor=th["text"], elinewidth=1.2, capsize=3)
            bh_t = p1["baselines_test"]["buy_and_hold"]["aggregate"]["sharpe"]
            ax.axhline(bh_t, color=th["amber"], linestyle="--", linewidth=1.3, label=f"Test Buy & Hold ({bh_t:+.2f})")
            ax.set_xticks(xs)
            ax.set_xticklabels([labels_map[k] for k in keys], fontsize=8.8)
            ax.set_ylabel("Annualized Sharpe Ratio")
            if "sparse_reward" in keys:
                si = keys.index("sparse_reward")
                ax.annotate(
                    "5/8 seeds: ≥1 short\nwipeout (LR = -3.77)",
                    xy=(si + w / 2, sw["architecture"]["sparse_reward"]["test"]["metrics"]["sharpe"]["ci95_hi"] + 0.03),
                    xytext=(si + w / 2, 0.72),
                    fontsize=7.8, color=th["rose"], ha="center",
                    arrowprops=dict(arrowstyle="->", color=th["rose"], lw=0.9),
                )
            ax.set_ylim(top=1.84)
            ax.legend(facecolor=th["ax_bg"], edgecolor=th["spine"], labelcolor=th["text"], fontsize=8.5, loc="upper right", ncol=3)
            plt.tight_layout()
            fig.savefig(assets_dir / f"arch-ablation-{mode}.png", dpi=150, facecolor=th["fig_bg"])
            plt.close(fig)


def main() -> None:
    root = Path(_REPO_ROOT)
    res_dir = root / "results"
    assets_dir = root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = str(root / "data" / "raw")

    p2_path = res_dir / "phase2_primary.json"
    if p2_path.exists():
        plot_primary(json.loads(p2_path.read_text(encoding="utf-8")), raw_dir, assets_dir)
        print("Saved assets/primary-{dark,light}.png")
    p3_path = res_dir / "phase3_walkforward.json"
    if p3_path.exists():
        plot_walkforward(json.loads(p3_path.read_text(encoding="utf-8")), assets_dir)
        print("Saved assets/walkforward-{dark,light}.png")
    p1_path = res_dir / "phase1_ablation.json"
    if p1_path.exists():
        plot_ablation(json.loads(p1_path.read_text(encoding="utf-8")), assets_dir)
        print("Saved assets/ablation-{dark,light}.png & arch-ablation-{dark,light}.png")


if __name__ == "__main__":
    main()
