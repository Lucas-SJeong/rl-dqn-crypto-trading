"""PyTorch TDQN Agent: off-policy n-step Double Dueling DQN with legal action masking."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BUY, HOLD, SELL, TDQNConfig
from .model import QNetwork, masked_softmax, resolve_device
from .replay import NStepReplayBuffer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_eval_action_from_q(
    q_values: np.ndarray,
    legal_mask: np.ndarray,
    policy: str = "greedy",
    threshold: float = 0.0,
    temperature: float = 1.0,
) -> int:
    """Select a single deterministic legal action from Q-values.

    - `greedy`: masked argmax_a Q(s, a).
    - `softmax`: masked Softmax pi(a|s); triggers BUY/SELL only when it is the
      highest-probability legal action *and* strictly exceeds `threshold` (else HOLD).
      Reduces to greedy when threshold <= 0.
    """
    if policy == "greedy" or threshold <= 0.0:
        masked_q = np.where(legal_mask, q_values, -np.inf)
        return int(np.argmax(masked_q))

    if policy != "softmax":
        raise ValueError(f"Unsupported eval_policy={policy!r}")

    pi = masked_softmax(q_values, legal_mask, temperature=temperature)
    best_a = int(np.argmax(pi))
    if best_a in (BUY, SELL) and pi[best_a] > threshold:
        return best_a
    return HOLD


class TDQNAgent:
    """n-Step Double Dueling DQN agent in PyTorch."""

    def __init__(self, config: TDQNConfig) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")

        self.rng = np.random.default_rng(config.seed)
        self.epsilon: float = float(config.epsilon_start)
        self.env_transitions: int = 0
        self.grad_steps: int = 0

        self.online_net = QNetwork(
            n_state=config.n_state,
            n_actions=config.n_actions,
            hidden_units=config.hidden_units,
            dueling=config.dueling,
            layer_norm=config.layer_norm,
            dropout=config.dropout,
        ).to(self.device)
        self.target_net = deepcopy(self.online_net).to(self.device)
        self.target_net.eval()
        for p in self.target_net.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.AdamW(
            self.online_net.parameters(),
            lr=config.alpha,
            weight_decay=config.weight_decay,
        )
        self.replay = NStepReplayBuffer(
            capacity=config.max_replay,
            n_state=config.n_state,
            n_actions=config.n_actions,
            seed=config.seed + 10_003,
        )

    def sync_target_network(self) -> None:
        self.target_net.load_state_dict(self.online_net.state_dict())

    @torch.no_grad()
    def _soft_update_target(self, tau: float) -> None:
        for tp, op in zip(self.target_net.parameters(), self.online_net.parameters()):
            tp.data.lerp_(op.data, tau)

    def _advance_epsilon(self, n_transitions: int) -> None:
        cfg = self.config
        self.env_transitions += int(n_transitions)
        if cfg.epsilon_decay_steps > 0:
            frac = min(1.0, self.env_transitions / float(cfg.epsilon_decay_steps))
            self.epsilon = cfg.epsilon_start + frac * (cfg.epsilon_min - cfg.epsilon_start)
        elif self.epsilon > cfg.epsilon_min:
            self.epsilon = max(
                cfg.epsilon_min,
                self.epsilon * (cfg.epsilon_decay ** n_transitions),
            )

    @torch.no_grad()
    def select_training_actions_batch(
        self, states: np.ndarray, legal_masks: np.ndarray
    ) -> np.ndarray:
        """Vectorized inventory-masked epsilon-greedy action selection."""
        b = states.shape[0]
        explore = self.rng.random(b) < self.epsilon
        actions = np.empty(b, dtype=np.int64)

        if np.any(~explore):
            was_training = self.online_net.training
            self.online_net.eval()
            s_t = torch.from_numpy(states[~explore]).to(self.device, non_blocking=True)
            q_vals = self.online_net(s_t).cpu().numpy()
            if was_training:
                self.online_net.train()
            m_sub = legal_masks[~explore]
            # Tiny jitter breaks exact ties uniformly at random
            jitter = self.rng.uniform(0.0, 1e-7, size=q_vals.shape)
            masked_q = np.where(m_sub, q_vals + jitter, -np.inf)
            actions[~explore] = np.argmax(masked_q, axis=-1)

        if np.any(explore):
            for idx in np.flatnonzero(explore):
                legal = np.flatnonzero(legal_masks[idx])
                actions[idx] = int(self.rng.choice(legal))

        self._advance_epsilon(b)
        return actions

    @torch.no_grad()
    def predict_q_single(self, state: np.ndarray) -> np.ndarray:
        was_training = self.online_net.training
        self.online_net.eval()
        s_t = torch.from_numpy(state[None, :]).to(self.device)
        q = self.online_net(s_t)[0].cpu().numpy()
        if was_training:
            self.online_net.train()
        return q

    def select_trade_action(
        self,
        state: np.ndarray,
        legal_mask: np.ndarray,
        policy: Optional[str] = None,
        threshold: Optional[float] = None,
        temperature: Optional[float] = None,
    ) -> int:
        q = self.predict_q_single(state)
        return select_eval_action_from_q(
            q,
            legal_mask,
            policy=self.config.eval_policy if policy is None else policy,
            threshold=self.config.trade_threshold if threshold is None else threshold,
            temperature=self.config.softmax_temperature if temperature is None else temperature,
        )

    def update(self, return_metrics: bool = True) -> Optional[Tuple[float, float]]:
        """Perform one off-policy n-step (Double) DQN Huber update.

        Returns `(loss, mean_q)` when `return_metrics=True`, or `None` while warming up
        or skipping host-device sync.
        """
        cfg = self.config
        if len(self.replay) < max(cfg.start_replay, cfg.batch_size):
            return None

        states, actions, rewards, next_states, dones, gammas, next_masks = (
            self.replay.sample(cfg.batch_size)
        )
        s = torch.from_numpy(states).to(self.device, non_blocking=True)
        a = torch.from_numpy(actions).to(self.device, non_blocking=True).unsqueeze(1)
        r = torch.from_numpy(rewards).to(self.device, non_blocking=True)
        ns = torch.from_numpy(next_states).to(self.device, non_blocking=True)
        d = torch.from_numpy(dones).to(self.device, non_blocking=True)
        g = torch.from_numpy(gammas).to(self.device, non_blocking=True)
        nm = torch.from_numpy(next_masks).to(self.device, non_blocking=True)

        self.online_net.train()
        q_all = self.online_net(s)
        q_pred = q_all.gather(1, a).squeeze(1)

        with torch.no_grad():
            q_next_target = self.target_net(ns)
            neg_inf = torch.tensor(-1e9, device=self.device, dtype=q_next_target.dtype)
            if cfg.double_dqn:
                if cfg.dropout > 0.0:
                    self.online_net.eval()
                q_next_online = self.online_net(ns)
                if cfg.dropout > 0.0:
                    self.online_net.train()
                q_next_online_masked = torch.where(nm, q_next_online, neg_inf)
                best_next_a = q_next_online_masked.argmax(dim=1, keepdim=True)
                q_next = q_next_target.gather(1, best_next_a).squeeze(1)
            else:
                q_next_target_masked = torch.where(nm, q_next_target, neg_inf)
                q_next = q_next_target_masked.max(dim=1).values

            bootstrap = torch.where(d > 0.5, torch.zeros_like(q_next), g * q_next)
            target = r + bootstrap

        loss = F.smooth_l1_loss(q_pred, target, beta=1.0)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip_norm > 0.0:
            nn.utils.clip_grad_norm_(self.online_net.parameters(), cfg.grad_clip_norm)
        self.optimizer.step()

        self.grad_steps += 1
        if cfg.tau > 0.0:
            self._soft_update_target(cfg.tau)
        elif self.grad_steps % max(1, cfg.target_sync_every) == 0:
            self.sync_target_network()

        if not return_metrics:
            return None
        return float(loss.item()), float(q_pred.detach().mean().item())

    def state_dict_cpu(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.online_net.state_dict().items()}

    def load_state_dict_cpu(self, state_dict: Dict[str, torch.Tensor]) -> None:
        self.online_net.load_state_dict({k: v.to(self.device) for k, v in state_dict.items()})
        self.sync_target_network()

    def save_weights(self, path: str) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.state_dict_cpu(),
            "config": asdict(self.config),
            "env_transitions": self.env_transitions,
            "grad_steps": self.grad_steps,
            "epsilon": self.epsilon,
        }
        torch.save(payload, out)

    def load_weights(self, path: str) -> bool:
        p = Path(path)
        if not p.exists():
            return False
        payload = torch.load(p, map_location=self.device, weights_only=True)
        if "model_state_dict" in payload:
            self.online_net.load_state_dict(payload["model_state_dict"])
            self.env_transitions = int(payload.get("env_transitions", 0))
            self.grad_steps = int(payload.get("grad_steps", 0))
        else:
            self.online_net.load_state_dict(payload)
        self.sync_target_network()
        return True
