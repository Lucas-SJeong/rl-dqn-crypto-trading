"""n-Step TD Episodic Training Loop for the Trading Deep Q-Network (TDQN)."""

import math
from typing import List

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
from .model import recall_q_values


def build_state_vector(
    row: pd.Series,
    inventory: float,
    hold_time: int,
    hold_time_scale: float = 50.0,
) -> List[float]:
    """Construct the 12-dimensional MDP state s_t = [10 market features, inventory, tanh(hold/50)]."""
    state = list(row.values)
    state.append(inventory)
    state.append(float(np.tanh(hold_time / hold_time_scale)))
    return state


def run_training_episode(agent: TDQNAgent, data: pd.DataFrame) -> List[int]:
    """Execute one stochastic intermittent-trading episode with n-step TD replay updates.

    At each decision step t:
        1. Execute inventory-masked action a_t and compute sparse realized log-return reward r_{t+1}.
        2. Advance by a stochastic interval `step ~ max(1, N(10, 5))` days to prevent daily over-trading.
        3. Once tau = t - n + 1 >= 0, compute the n-step bootstrapped return:
               G_{tau:tau+n} = sum_{k=tau+1}^{min(tau+n, T)} gamma^{k-tau-1} * r_k
                               + 1[tau + n < T] * gamma^n * Q(s_{tau+n}, a_{tau+n}; theta^-)
        4. Push (s_tau, a_tau, G_{tau:tau+n}) into replay memory and run a mini-batch update.
        5. Synchronize target network weights at episode termination.
    """
    cfg = agent.config
    buy_price = 0.0
    sell_price = 0.0
    hold_time = 1
    hold_time_tracker: List[int] = []
    reward_tracker: List[float] = [0.0]

    # Stochastic episode offset and holding step for intermittent trading generalization
    max_start = max(1, min(100, len(data) - 10))
    start = int(np.random.rand() * max_start) + 1
    step = max(1, int(np.random.normal(cfg.step_mean, cfg.step_std)) + 1)

    curr_inventory = NO_INVENTORY
    curr_state = build_state_vector(
        data.iloc[start], curr_inventory, hold_time, cfg.hold_time_scale
    )
    state_tracker = [curr_state]

    curr_action = agent.select_training_action(curr_state)
    action_tracker = [curr_action]

    horizon_t = float("inf")
    t = 0
    last_idx = len(data) - step

    for i in range(start, last_idx, step):
        terminal = (i + step) >= last_idx

        if t < horizon_t:
            reward = 0.0
            close_price = max(float(data["close"].iloc[i]), 1e-8)

            if curr_inventory == LONG_INVENTORY:
                if terminal or curr_action == SELL:
                    sell_price = close_price
                    reward = math.log(sell_price / max(buy_price, 1e-8))
                    hold_time_tracker.append(hold_time)
                    hold_time = 1
                    next_inventory = NO_INVENTORY
                else:
                    next_inventory = curr_inventory

            elif curr_inventory == SHORT_INVENTORY:
                if terminal or curr_action == BUY:
                    buy_price = close_price
                    reward = math.log(max(sell_price, 1e-8) / buy_price)
                    hold_time_tracker.append(hold_time)
                    hold_time = 1
                    next_inventory = NO_INVENTORY
                else:
                    next_inventory = curr_inventory

            else:  # NO_INVENTORY
                if curr_action == BUY:
                    next_inventory = LONG_INVENTORY
                    buy_price = close_price
                    hold_time = 2
                elif curr_action == SELL:
                    next_inventory = SHORT_INVENTORY
                    sell_price = close_price
                    hold_time = 2
                else:
                    next_inventory = curr_inventory

            reward_tracker.append(reward)

            if curr_action == HOLD and next_inventory != NO_INVENTORY:
                hold_time += step

            next_state = build_state_vector(
                data.iloc[i + step], next_inventory, hold_time, cfg.hold_time_scale
            )
            state_tracker.append(next_state)

            if terminal:
                horizon_t = t + 1
            else:
                next_action = agent.select_training_action(next_state)
                action_tracker.append(next_action)

        # Compute n-step TD target for transition at time tau
        tau = t - cfg.n_step_td + 1
        if tau >= 0:
            upper_k = int(min(tau + cfg.n_step_td, horizon_t))
            g_return = 0.0
            for k in range(tau + 1, upper_k + 1):
                g_return += (cfg.gamma ** (k - tau - 1)) * reward_tracker[k]

            if tau + cfg.n_step_td < horizon_t:
                bootstrap_state = np.asarray(state_tracker[tau + cfg.n_step_td])
                bootstrap_action = action_tracker[tau + cfg.n_step_td]
                q_bootstrap = recall_q_values(
                    agent.target_net, bootstrap_state, cfg.n_state
                )[bootstrap_action]
                g_return += (cfg.gamma ** cfg.n_step_td) * float(q_bootstrap)

            agent.remember(state_tracker[tau], action_tracker[tau], g_return)
            agent.replay_update()

        if terminal:
            break

        curr_state = next_state
        curr_action = next_action
        curr_inventory = next_inventory
        t += 1

    # Episodic hard update of the target Q-network
    agent.sync_target_network()
    return hold_time_tracker


def train_tdqn(
    train_data: pd.DataFrame,
    config: TDQNConfig,
    episodes: int = 50,
    resume: bool = True,
) -> TDQNAgent:
    """Train a TDQN agent over `episodes` episodes and save learned Q-network weights."""
    agent = TDQNAgent(config)

    if resume and agent.load_weights(config.weights_path):
        print(f"[TDQN] Loaded existing weights from {config.weights_path}")
    else:
        print("[TDQN] Initialized fresh Q-network weights")

    for ep in range(1, episodes + 1):
        hold_times = run_training_episode(agent, train_data)
        avg_hold = float(np.mean(hold_times)) if hold_times else 0.0
        print(
            f"[Episode {ep:03d}/{episodes:03d}] "
            f"avg_hold={avg_hold:.2f}d | epsilon={agent.epsilon:.4f} | "
            f"replay_size={len(agent.replay_memory)}"
        )

    agent.save_weights(config.weights_path)
    print(f"[TDQN] Saved trained weights to {config.weights_path}")
    return agent
