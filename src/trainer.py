"""Vectorized training loop with validation-based checkpoint selection (no test peeking)."""

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from .agent import TDQNAgent, seed_everything
from .config import TDQNConfig
from .data_preprocessing import AssetArray
from .env import VectorTradingEnv, legal_action_masks
from .evaluator import evaluate_agent_multi_asset
from .replay import NStepAccumulator


@dataclass
class TrainResult:
    agent: TDQNAgent
    best_val_score: float
    best_step: int
    best_state_dict: Optional[Dict]
    final_state_dict: Dict
    history: List[Dict[str, float]]
    elapsed_sec: float


def train_tdqn(
    train_assets: List[AssetArray],
    val_assets: Optional[Sequence[AssetArray]],
    config: TDQNConfig,
    save_best_path: Optional[str] = None,
    verbose: bool = False,
) -> TrainResult:
    """Train one TDQN seed on `train_assets`, selecting best checkpoint solely on `val_assets`."""
    t0 = time.perf_counter()
    seed_everything(config.seed)

    env = VectorTradingEnv(
        assets=train_assets,
        num_envs=config.num_envs,
        episode_len=config.episode_len,
        cost_rate=config.cost_rate,
        reward_mode=config.reward_mode,
        allow_short=config.allow_short,
        hold_time_scale=config.hold_time_scale,
        pnl_scale=config.pnl_scale,
        seed=config.seed,
    )
    agent = TDQNAgent(config)
    accum = NStepAccumulator(config.num_envs, config.n_step_td, config.gamma)

    obs, masks = env.reset()
    n_vec = config.num_envs
    n_iters = max(1, (config.total_env_steps + n_vec - 1) // n_vec)
    next_eval_at = config.eval_every if val_assets else config.total_env_steps + 1

    best_val_score = -float("inf")
    best_step = 0
    best_sd: Optional[Dict] = None
    fallback_val_score = -float("inf")
    fallback_step = 0
    fallback_sd: Optional[Dict] = None

    loss_buf: List[float] = []
    q_buf: List[float] = []
    history: List[Dict[str, float]] = []

    for it in range(1, n_iters + 1):
        actions = agent.select_training_actions_batch(obs, masks)
        next_obs, next_masks, raw_rewards, dones, term_obs = env.step(actions)
        scaled_rewards = raw_rewards * float(config.reward_scale)

        # After force-close on terminal, position is flat (all legal actions valid; gamma_eff=0)
        buf_next_masks = next_masks.copy()
        if np.any(dones):
            buf_next_masks[dones] = legal_action_masks(
                np.zeros(int(np.sum(dones)), dtype=np.float64), config.allow_short
            )

        accum.add_batch(
            states=obs,
            actions=actions,
            rewards=scaled_rewards,
            next_states=term_obs,
            dones=dones,
            next_masks=buf_next_masks,
            buffer=agent.replay,
        )
        obs = next_obs
        masks = next_masks

        for u in range(config.updates_per_step):
            upd = agent.update(return_metrics=(u == 0 and it % 50 == 0))
            if upd is not None:
                loss_buf.append(upd[0])
                q_buf.append(upd[1])

        env_steps = it * n_vec
        if val_assets and (env_steps >= next_eval_at or it == n_iters):
            val_res = evaluate_agent_multi_asset(agent, val_assets)
            agg = val_res["aggregate"]
            val_sharpe = float(agg["sharpe"])
            val_trades = int(agg["trade_count"])
            val_lr = float(agg["cumulative_log_return"])

            mean_loss = float(np.mean(loss_buf)) if loss_buf else 0.0
            mean_q = float(np.mean(q_buf)) if q_buf else 0.0
            loss_buf.clear()
            q_buf.clear()

            rec = {
                "step": env_steps,
                "epsilon": agent.epsilon,
                "loss": mean_loss,
                "mean_q": mean_q,
                "val_sharpe": val_sharpe,
                "val_log_return": val_lr,
                "val_trades": val_trades,
                "val_mdd_pct": float(agg["max_drawdown_pct"]),
            }
            history.append(rec)

            # Track fallback regardless of trade count in case agent is ultra-conservative
            if val_sharpe > fallback_val_score:
                fallback_val_score = val_sharpe
                fallback_step = env_steps
                fallback_sd = agent.state_dict_cpu()

            if val_trades >= config.min_val_trades and val_sharpe > best_val_score:
                best_val_score = val_sharpe
                best_step = env_steps
                best_sd = agent.state_dict_cpu()

            if verbose:
                print(
                    f"[seed={config.seed} step={env_steps:6d}/{config.total_env_steps}] "
                    f"eps={agent.epsilon:.3f} loss={mean_loss:.4f} q={mean_q:+.3f} "
                    f"val_sh={val_sharpe:+.3f} val_lr={val_lr:+.4f} trades={val_trades}"
                )
            next_eval_at += config.eval_every

    final_sd = agent.state_dict_cpu()
    if best_sd is None and fallback_sd is not None:
        best_sd = fallback_sd
        best_val_score = fallback_val_score
        best_step = fallback_step

    if best_sd is not None:
        agent.load_state_dict_cpu(best_sd)

    if save_best_path is not None:
        agent.save_weights(save_best_path)

    elapsed = time.perf_counter() - t0
    return TrainResult(
        agent=agent,
        best_val_score=best_val_score,
        best_step=best_step,
        best_state_dict=best_sd,
        final_state_dict=final_sd,
        history=history,
        elapsed_sec=elapsed,
    )
