"""Command-line entry point for data preparation, TDQN training, and backtest evaluation."""

import argparse

from src.config import TDQNConfig
from src.data_preprocessing import load_dataset, prepare_datasets
from src.evaluator import evaluate_tdqn
from src.trainer import train_tdqn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trading Deep Q-Network (TDQN) — n-Step TD RL Agent for Crypto Trading"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # prepare
    p_prep = sub.add_parser("prepare", help="Fetch Binance OHLCV via CCXT and preprocess features")
    p_prep.add_argument("--train-symbol", default="LRC/USDT")
    p_prep.add_argument("--test-symbol", default="BTC/USDT")
    p_prep.add_argument("--limit", type=int, default=1000)
    p_prep.add_argument("--out-dir", default="data")

    # train
    p_train = sub.add_parser("train", help="Train TDQN agent with n-step TD and experience replay")
    p_train.add_argument("--data", default="data/train_features.csv")
    p_train.add_argument("--episodes", type=int, default=50)
    p_train.add_argument("--alpha", type=float, default=0.0003)
    p_train.add_argument("--gamma", type=float, default=0.95)
    p_train.add_argument("--epsilon-decay", type=float, default=0.999)
    p_train.add_argument("--batch-size", type=int, default=24)
    p_train.add_argument("--n-step", type=int, default=3)
    p_train.add_argument("--weights", default="weights/tdqn.weights.h5")
    p_train.add_argument("--fresh", action="store_true", help="Ignore existing weights")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Backtest trained TDQN policy with Softmax gating")
    p_eval.add_argument("--data", default="data/test_features.csv")
    p_eval.add_argument("--step", type=int, default=1)
    p_eval.add_argument("--threshold", type=float, default=0.333)
    p_eval.add_argument("--weights", default="weights/tdqn.weights.h5")
    p_eval.add_argument("--no-plot", action="store_true")
    p_eval.add_argument("--save-dir", default=None)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.command == "prepare":
        cfg = TDQNConfig(
            train_symbol=args.train_symbol,
            test_symbol=args.test_symbol,
            ohlcv_limit=args.limit,
        )
        train_df, test_df = prepare_datasets(cfg, output_dir=args.out_dir)
        print(
            f"[Prepare] Saved train ({len(train_df)} rows) and test ({len(test_df)} rows) "
            f"feature matrices to {args.out_dir}/"
        )

    elif args.command == "train":
        cfg = TDQNConfig(
            alpha=args.alpha,
            gamma=args.gamma,
            epsilon_decay=args.epsilon_decay,
            batch_size=args.batch_size,
            n_step_td=args.n_step,
            weights_path=args.weights,
        )
        train_df = load_dataset(args.data)
        train_tdqn(train_df, cfg, episodes=args.episodes, resume=not args.fresh)

    elif args.command == "evaluate":
        cfg = TDQNConfig(
            trade_threshold=args.threshold,
            weights_path=args.weights,
        )
        test_df = load_dataset(args.data)
        evaluate_tdqn(
            test_df,
            cfg,
            step=args.step,
            threshold=args.threshold,
            plot=not args.no_plot,
            save_dir=args.save_dir,
        )


if __name__ == "__main__":
    main()
