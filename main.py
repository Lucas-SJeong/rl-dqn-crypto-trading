"""CLI entry point for data download, PyTorch TDQN training, and backtest evaluation."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.agent import TDQNAgent
from src.config import DEFAULT_SYMBOLS, TDQNConfig
from src.data_preprocessing import (
    build_asset_arrays,
    download_or_load_raw,
    format_date_range,
    split_assets_chronologically,
)
from src.evaluator import eval_baselines_multi_asset, evaluate_agent_multi_asset
from src.trainer import train_tdqn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leak-free PyTorch n-Step Double Dueling TDQN for Crypto Trading"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # prepare
    p_prep = sub.add_parser("prepare", help="Download paginated Binance OHLCV via CCXT")
    p_prep.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    p_prep.add_argument("--timeframes", nargs="+", default=["1d", "4h"])
    p_prep.add_argument("--since", default="2017-08-01")
    p_prep.add_argument("--raw-dir", default="data/raw")
    p_prep.add_argument("--force", action="store_true")

    # train
    p_train = sub.add_parser("train", help="Train a single TDQN seed with val checkpointing")
    p_train.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    p_train.add_argument("--train-symbols", nargs="+", default=None)
    p_train.add_argument("--eval-symbols", nargs="+", default=None)
    p_train.add_argument("--timeframe", default="1d", choices=["1d", "4h", "1h"])
    p_train.add_argument("--train-end", default="2023-07-01")
    p_train.add_argument("--val-end", default="2024-07-01")
    p_train.add_argument("--norm-window", type=int, default=252)
    p_train.add_argument("--steps", type=int, default=150_000)
    p_train.add_argument("--eval-every", type=int, default=10_000)
    p_train.add_argument("--alpha", type=float, default=3e-4)
    p_train.add_argument("--gamma", type=float, default=0.99)
    p_train.add_argument("--n-step", type=int, default=3)
    p_train.add_argument("--batch-size", type=int, default=256)
    p_train.add_argument("--hidden", type=int, default=128)
    p_train.add_argument("--fee-rate", type=float, default=0.001)
    p_train.add_argument("--slippage-rate", type=float, default=0.0002)
    p_train.add_argument("--reward-mode", default="dense", choices=["dense", "sparse"])
    p_train.add_argument("--no-dueling", action="store_true")
    p_train.add_argument("--no-double", action="store_true")
    p_train.add_argument("--long-only", action="store_true")
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--device", default="auto")
    p_train.add_argument("--weights", default="weights/tdqn.pt")
    p_train.add_argument("--raw-dir", default="data/raw")
    p_train.add_argument("--verbose", action="store_true")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate saved TDQN weights on held-out test set")
    p_eval.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    p_eval.add_argument("--timeframe", default="1d", choices=["1d", "4h", "1h"])
    p_eval.add_argument("--train-end", default="2023-07-01")
    p_eval.add_argument("--val-end", default="2024-07-01")
    p_eval.add_argument("--norm-window", type=int, default=252)
    p_eval.add_argument("--policy", default="greedy", choices=["greedy", "softmax"])
    p_eval.add_argument("--threshold", type=float, default=0.0)
    p_eval.add_argument("--fee-rate", type=float, default=0.001)
    p_eval.add_argument("--slippage-rate", type=float, default=0.0002)
    p_eval.add_argument("--long-only", action="store_true")
    p_eval.add_argument("--weights", default="weights/tdqn.pt")
    p_eval.add_argument("--raw-dir", default="data/raw")
    p_eval.add_argument("--out-json", default=None)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.command == "prepare":
        for tf in args.timeframes:
            print(f"=== Preparing {tf} OHLCV ({args.since} -> latest closed bar) ===", flush=True)
            for sym in args.symbols:
                ds = download_or_load_raw(
                    [sym], timeframe=tf, raw_dir=args.raw_dir,
                    since_date=args.since, force=args.force,
                )
                df = ds[sym]
                s = pd.Timestamp(int(df["timestamp"].iloc[0]), unit="ms", tz="UTC").strftime("%Y-%m-%d")
                e = pd.Timestamp(int(df["timestamp"].iloc[-1]), unit="ms", tz="UTC").strftime("%Y-%m-%d")
                c0 = float(df["close"].iloc[0])
                c1 = float(df["close"].iloc[-1])
                print(f"  {sym:10s} {tf}: {len(df):6d} bars  [{s} .. {e}]  close {c0:.4f} -> {c1:.4f}", flush=True)

    elif args.command == "train":
        raw = download_or_load_raw(args.symbols, timeframe=args.timeframe, raw_dir=args.raw_dir)
        assets = build_asset_arrays(raw, norm_window=args.norm_window)
        train_a, val_a, test_a = split_assets_chronologically(
            assets,
            train_end=args.train_end,
            val_end=args.val_end,
            train_symbols=args.train_symbols,
            eval_symbols=args.eval_symbols,
        )
        ep_len = 256 if args.timeframe == "1d" else 512
        cfg = TDQNConfig(
            symbols=tuple(args.symbols),
            timeframe=args.timeframe,
            norm_window=args.norm_window,
            total_env_steps=args.steps,
            eval_every=args.eval_every,
            episode_len=ep_len,
            alpha=args.alpha,
            gamma=args.gamma,
            n_step_td=args.n_step,
            batch_size=args.batch_size,
            hidden_units=args.hidden,
            fee_rate=args.fee_rate,
            slippage_rate=args.slippage_rate,
            reward_mode=args.reward_mode,
            dueling=not args.no_dueling,
            double_dqn=not args.no_double,
            allow_short=not args.long_only,
            seed=args.seed,
            device=args.device,
            weights_path=args.weights,
        )
        print(
            f"[Train] {args.timeframe} | train={len(train_a)} val={len(val_a)} test={len(test_a)} "
            f"| device={args.device} | steps={args.steps} | cost={cfg.cost_rate*1e4:.1f} bps/side"
        )
        res = train_tdqn(train_a, val_a, cfg, save_best_path=args.weights, verbose=args.verbose)
        print(
            f"[Done] elapsed={res.elapsed_sec:.2f}s | best_val_sharpe={res.best_val_score:+.3f} "
            f"at step {res.best_step} | saved -> {args.weights}"
        )
        if test_a:
            ev = evaluate_agent_multi_asset(res.agent, test_a)
            agg = ev["aggregate"]
            print(
                f"[Held-Out Test] log_ret={agg['cumulative_log_return']:+.4f} "
                f"ret={agg['total_return_pct']:+.2f}% sharpe={agg['sharpe']:+.3f} "
                f"mdd={agg['max_drawdown_pct']:.2f}% trades={agg['trade_count']} "
                f"win={agg['win_rate_pct']:.1f}% exp={agg['exposure_pct']:.1f}%"
            )

    elif args.command == "evaluate":
        import torch

        payload = torch.load(args.weights, map_location="cpu", weights_only=True)
        cfg_dict = payload.get("config", {})
        cfg_dict["symbols"] = tuple(cfg_dict.get("symbols", args.symbols))
        cfg = TDQNConfig(**{k: v for k, v in cfg_dict.items() if hasattr(TDQNConfig, k)})
        cfg.fee_rate = args.fee_rate
        cfg.slippage_rate = args.slippage_rate
        cfg.allow_short = not args.long_only
        cfg.eval_policy = args.policy
        cfg.trade_threshold = args.threshold
        cfg.device = "cpu"

        agent = TDQNAgent(cfg)
        agent.load_weights(args.weights)

        raw = download_or_load_raw(args.symbols, timeframe=args.timeframe, raw_dir=args.raw_dir)
        assets = build_asset_arrays(raw, norm_window=args.norm_window)
        _, _, test_a = split_assets_chronologically(
            assets, train_end=args.train_end, val_end=args.val_end, eval_symbols=args.symbols
        )
        for a in test_a:
            s, e = format_date_range(a)
            print(f"  Test slice {a.symbol}: {len(a)} bars [{s} .. {e}]")

        ev = evaluate_agent_multi_asset(agent, test_a, timeframe=args.timeframe)
        base = eval_baselines_multi_asset(
            test_a, cost_rate=cfg.cost_rate, allow_short=cfg.allow_short, timeframe=args.timeframe
        )
        print("TDQN aggregate:", json.dumps(ev["aggregate"], indent=2))
        print("Buy & Hold:", json.dumps(base["buy_and_hold"]["aggregate"], indent=2))
        print("Momentum(20):", json.dumps(base["momentum_20"]["aggregate"], indent=2))
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "tdqn": ev["aggregate"],
                        "per_asset": {k: v.to_summary_dict() for k, v in ev["per_asset"].items()},
                        "buy_and_hold": base["buy_and_hold"],
                        "momentum_20": base["momentum_20"],
                    },
                    f,
                    indent=2,
                )


if __name__ == "__main__":
    main()
