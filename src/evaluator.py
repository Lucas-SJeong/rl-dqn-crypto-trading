"""Backtest evaluation and visualization for a trained TDQN trading policy."""

from dataclasses import dataclass
import math
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .agent import TDQNAgent
from .config import (
    BUY,
    HOLD,
    LONG_INVENTORY,
    NO_INVENTORY,
    SELL,
    SHORT_INVENTORY,
    TDQNConfig,
)
from .trainer import build_state_vector


@dataclass
class EvaluationResult:
    """Summary metrics and trade signals from a TDQN evaluation rollout."""

    cumulative_log_return: float
    trade_count: int
    average_hold_days: float
    profit_curve: List[float]
    buy_indices: List[int]
    sell_indices: List[int]


def evaluate_tdqn(
    test_data: pd.DataFrame,
    config: TDQNConfig,
    step: int = 1,
    threshold: Optional[float] = None,
    plot: bool = True,
    save_dir: Optional[str] = None,
) -> EvaluationResult:
    """Evaluate a trained TDQN agent on out-of-sample data using Softmax confidence gating."""
    active_threshold = threshold if threshold is not None else config.trade_threshold
    agent = TDQNAgent(config)

    if agent.load_weights(config.weights_path):
        print(f"[Eval] Loaded weights from {config.weights_path}")
    else:
        print("[Eval] Warning: weight file not found; evaluating randomly initialized Q-network")

    buy_price = 0.0
    sell_price = 0.0
    cumulative_profit = 0.0
    profit_curve: List[float] = []
    hold_time = 1
    hold_time_tracker: List[int] = []
    trade_count = 0
    buy_marks: List[int] = []
    sell_marks: List[int] = []
    curr_inventory = NO_INVENTORY

    for i in range(0, len(test_data), step):
        terminal = i >= len(test_data) - step
        close_price = max(float(test_data["close"].iloc[i]), 1e-8)

        curr_state = build_state_vector(
            test_data.iloc[i], curr_inventory, hold_time, config.hold_time_scale
        )
        action = agent.select_trade_action(curr_state, active_threshold)

        if curr_inventory == LONG_INVENTORY:
            if terminal or action == SELL:
                curr_inventory = NO_INVENTORY
                sell_price = close_price
                log_ret = math.log(sell_price / max(buy_price, 1e-8))
                cumulative_profit += log_ret
                profit_curve.append(cumulative_profit)
                hold_time_tracker.append(hold_time)
                hold_time = 1
                trade_count += 1
                sell_marks.append(i)
                print(
                    f"  [t={i:04d}] Long Exit  | price={sell_price:.4f} | log_return={log_ret:+.4f}"
                )

        elif curr_inventory == SHORT_INVENTORY:
            if terminal or action == BUY:
                curr_inventory = NO_INVENTORY
                buy_price = close_price
                log_ret = math.log(max(sell_price, 1e-8) / buy_price)
                cumulative_profit += log_ret
                profit_curve.append(cumulative_profit)
                hold_time_tracker.append(hold_time)
                hold_time = 1
                trade_count += 1
                buy_marks.append(i)
                print(
                    f"  [t={i:04d}] Short Exit | price={buy_price:.4f} | log_return={log_ret:+.4f}"
                )

        else:  # NO_INVENTORY
            if not terminal and action == BUY:
                curr_inventory = LONG_INVENTORY
                buy_price = close_price
                hold_time = 2
                buy_marks.append(i)
                print(f"  [t={i:04d}] Long Entry | price={buy_price:.4f}")
            elif not terminal and action == SELL:
                curr_inventory = SHORT_INVENTORY
                sell_price = close_price
                hold_time = 2
                sell_marks.append(i)
                print(f"  [t={i:04d}] Short Entry| price={sell_price:.4f}")

        if action == HOLD and curr_inventory != NO_INVENTORY:
            hold_time += step

    avg_hold = float(np.mean(hold_time_tracker)) if hold_time_tracker else 0.0
    print(
        f"\n[Eval Summary] Cumulative Log-Return = {cumulative_profit:+.4f} | "
        f"Closed Trades = {trade_count} | Avg Hold = {avg_hold:.2f} days"
    )

    if plot or save_dir:
        _plot_results(test_data, profit_curve, buy_marks, sell_marks, show=plot, save_dir=save_dir)

    return EvaluationResult(
        cumulative_log_return=cumulative_profit,
        trade_count=trade_count,
        average_hold_days=avg_hold,
        profit_curve=profit_curve,
        buy_indices=buy_marks,
        sell_indices=sell_marks,
    )


def _plot_results(
    test_data: pd.DataFrame,
    profit_curve: List[float],
    buy_marks: List[int],
    sell_marks: List[int],
    show: bool = True,
    save_dir: Optional[str] = None,
) -> None:
    """Render accumulated log-return curve and buy/sell signal overlays."""
    plt.figure(figsize=(8, 5))
    plt.plot(profit_curve, linewidth=1.5, color="#e11d48", marker="o", markersize=4)
    plt.title("Accumulated Log-Return Across Closed Trades")
    plt.xlabel("Trade Index")
    plt.ylabel("Cumulative Log-Return")
    plt.grid(alpha=0.25)
    if save_dir:
        plt.savefig(f"{save_dir}/accumulated_profit.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    plt.figure(figsize=(10, 5))
    x_axis = np.arange(len(test_data))
    plt.plot(x_axis, test_data["close"], color="#10b981", linewidth=1.1, label="Scaled Close Price")
    if buy_marks:
        plt.plot(
            buy_marks,
            test_data.iloc[buy_marks]["close"],
            "^",
            markersize=8,
            markerfacecolor="#ef4444",
            alpha=0.8,
            markeredgecolor="#374151",
            label="Buy",
        )
    if sell_marks:
        plt.plot(
            sell_marks,
            test_data.iloc[sell_marks]["close"],
            "s",
            markersize=8,
            markerfacecolor="#3b82f6",
            alpha=0.8,
            markeredgecolor="#374151",
            label="Sell",
        )
    plt.title("TDQN Evaluation Trade Signals")
    plt.xlabel("Time Step (Days)")
    plt.ylabel("Normalized Close")
    plt.legend()
    plt.grid(alpha=0.25)
    if save_dir:
        plt.savefig(f"{save_dir}/trade_signals.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()
