"""Vectorized trading environment for fast, leak-free multi-asset RL training."""

import math
from typing import List, Tuple

import numpy as np

from .config import (
    BUY,
    HOLD,
    LONG_INVENTORY,
    NO_INVENTORY,
    SELL,
    SHORT_INVENTORY,
)
from .data_preprocessing import AssetArray


def legal_action_masks(inventory: np.ndarray, allow_short: bool = True) -> np.ndarray:
    """Return boolean legal action mask of shape (B, 3) for [BUY, SELL, HOLD]."""
    b = inventory.shape[0]
    masks = np.zeros((b, 3), dtype=bool)
    masks[:, HOLD] = True
    is_flat = inventory == NO_INVENTORY
    is_long = inventory == LONG_INVENTORY
    is_short = inventory == SHORT_INVENTORY
    masks[is_flat, BUY] = True
    if allow_short:
        masks[is_flat, SELL] = True
    masks[is_long, SELL] = True
    masks[is_short, BUY] = True
    return masks


def legal_action_mask_scalar(inventory: float, allow_short: bool = True) -> np.ndarray:
    mask = np.array([False, False, True], dtype=bool)
    if inventory == NO_INVENTORY:
        mask[BUY] = True
        mask[SELL] = allow_short
    elif inventory == LONG_INVENTORY:
        mask[SELL] = True
    elif inventory == SHORT_INVENTORY:
        mask[BUY] = True
    return mask


class VectorTradingEnv:
    """Batched NumPy trading environment sampling contiguous bar windows across assets.

    Reward is always computed from **raw unscaled close prices** with explicit one-way
    transaction cost + slippage (`cost_rate`). Features come strictly from the causally
    normalized `AssetArray.features` matrix.
    """

    def __init__(
        self,
        assets: List[AssetArray],
        num_envs: int = 16,
        episode_len: int = 256,
        cost_rate: float = 0.0012,
        reward_mode: str = "dense",
        allow_short: bool = True,
        hold_time_scale: float = 50.0,
        pnl_scale: float = 0.10,
        seed: int = 42,
    ) -> None:
        if not assets:
            raise ValueError("VectorTradingEnv requires at least one AssetArray.")
        if reward_mode not in ("dense", "sparse"):
            raise ValueError(f"Unsupported reward_mode={reward_mode!r}")

        self.assets = assets
        self.num_assets = len(assets)
        self.n_market = int(assets[0].features.shape[1])
        self.n_state = self.n_market + 3
        self.num_envs = int(num_envs)
        self.episode_len = int(episode_len)
        self.cost_rate = float(cost_rate)
        self.fee_log = -math.log(max(1.0 - self.cost_rate, 1e-8))
        self.reward_mode = reward_mode
        self.allow_short = bool(allow_short)
        self.hold_time_scale = float(hold_time_scale)
        self.pnl_scale = float(pnl_scale)
        self.rng = np.random.default_rng(seed)

        # Validate minimum window length per asset; sample assets proportionally to length
        self.asset_lengths = np.array([len(a) for a in assets], dtype=np.int64)
        self.eff_ep_lens = np.minimum(self.asset_lengths - 1, self.episode_len)
        if np.any(self.eff_ep_lens < 4):
            raise ValueError("All training assets must have at least 5 bars.")
        weights = self.asset_lengths.astype(np.float64)
        self.asset_probs = weights / weights.sum()

        # Per-env state
        self.asset_idx = np.zeros(self.num_envs, dtype=np.int64)
        self.bar_idx = np.zeros(self.num_envs, dtype=np.int64)
        self.step_in_ep = np.zeros(self.num_envs, dtype=np.int64)
        self.ep_len = np.zeros(self.num_envs, dtype=np.int64)
        self.inventory = np.zeros(self.num_envs, dtype=np.float64)
        self.entry_price = np.ones(self.num_envs, dtype=np.float64)
        self.hold_bars = np.zeros(self.num_envs, dtype=np.int64)

    def _reset_env(self, e: int) -> None:
        ai = int(self.rng.choice(self.num_assets, p=self.asset_probs))
        length = int(self.asset_lengths[ai])
        elen = int(self.eff_ep_lens[ai])
        max_start = length - elen - 1
        start = int(self.rng.integers(0, max_start + 1)) if max_start > 0 else 0
        self.asset_idx[e] = ai
        self.bar_idx[e] = start
        self.step_in_ep[e] = 0
        self.ep_len[e] = elen
        self.inventory[e] = NO_INVENTORY
        self.entry_price[e] = 1.0
        self.hold_bars[e] = 0

    def _build_obs(self) -> np.ndarray:
        obs = np.empty((self.num_envs, self.n_state), dtype=np.float32)
        for e in range(self.num_envs):
            a = self.assets[int(self.asset_idx[e])]
            t = int(self.bar_idx[e])
            obs[e, : self.n_market] = a.features[t]
            pos = self.inventory[e]
            obs[e, self.n_market] = pos
            obs[e, self.n_market + 1] = math.tanh(self.hold_bars[e] / self.hold_time_scale)
            if pos != NO_INVENTORY:
                p_now = float(a.close[t])
                gross = pos * (p_now - self.entry_price[e]) / max(self.entry_price[e], 1e-8)
                obs[e, self.n_market + 2] = math.tanh(gross / self.pnl_scale)
            else:
                obs[e, self.n_market + 2] = 0.0
        return obs

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        for e in range(self.num_envs):
            self._reset_env(e)
        return self._build_obs(), legal_action_masks(self.inventory, self.allow_short)

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance all envs by 1 bar.

        Returns:
            obs_after_reset: (B, n_state) next obs (already reset for done envs)
            masks_after_reset: (B, 3) bool legal action mask for obs_after_reset
            rewards: (B,) float32 unscaled log-return reward (net of cost)
            dones: (B,) bool terminal flags
            terminal_obs: (B, n_state) next obs *before* auto-reset (for bootstrapping)
        """
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        fee_log = self.fee_log

        for e in range(self.num_envs):
            a = self.assets[int(self.asset_idx[e])]
            t = int(self.bar_idx[e])
            p_now = float(a.close[t])
            p_next = float(a.close[t + 1])
            act = int(actions[e])
            pos = self.inventory[e]
            is_last_decision = (self.step_in_ep[e] + 1) >= self.ep_len[e]

            r = 0.0
            if pos == LONG_INVENTORY:
                if act == SELL or is_last_decision:
                    # Exit long at p_now
                    if self.reward_mode == "sparse":
                        gross = max(1e-4, p_now / max(self.entry_price[e], 1e-8))
                        r += math.log(gross)
                    r -= fee_log
                    pos = NO_INVENTORY
                    self.hold_bars[e] = 0
                else:
                    self.hold_bars[e] += 1
            elif pos == SHORT_INVENTORY:
                if act == BUY or is_last_decision:
                    # Exit short at p_now (1x unleveraged)
                    if self.reward_mode == "sparse":
                        gross = max(1e-4, 2.0 - p_now / max(self.entry_price[e], 1e-8))
                        r += math.log(gross)
                    r -= fee_log
                    pos = NO_INVENTORY
                    self.hold_bars[e] = 0
                else:
                    self.hold_bars[e] += 1
            else:  # NO_INVENTORY
                if not is_last_decision:
                    if act == BUY:
                        pos = LONG_INVENTORY
                        self.entry_price[e] = p_now
                        self.hold_bars[e] = 1
                        r -= fee_log
                    elif act == SELL and self.allow_short:
                        pos = SHORT_INVENTORY
                        self.entry_price[e] = p_now
                        self.hold_bars[e] = 1
                        r -= fee_log

            # Exact un-rebalanced mark-to-market increment (telescopes identically to sparse for long & short)
            if self.reward_mode == "dense" and pos != NO_INVENTORY:
                ep = max(self.entry_price[e], 1e-8)
                mtm_now = max(1e-4, 1.0 + pos * (p_now / ep - 1.0))
                mtm_next = max(1e-4, 1.0 + pos * (p_next / ep - 1.0))
                r += math.log(mtm_next / mtm_now)

            # Liquidate if 1x short wipes out
            if pos == SHORT_INVENTORY and p_next >= 2.0 * self.entry_price[e]:
                if self.reward_mode == "sparse":
                    r += math.log(1e-4)
                r -= fee_log
                pos = NO_INVENTORY
                self.hold_bars[e] = 0

            self.inventory[e] = pos
            self.bar_idx[e] = t + 1
            self.step_in_ep[e] += 1
            rewards[e] = r
            dones[e] = is_last_decision

        terminal_obs = self._build_obs()
        for e in range(self.num_envs):
            if dones[e]:
                self._reset_env(e)
        obs = self._build_obs()
        masks = legal_action_masks(self.inventory, self.allow_short)
        return obs, masks, rewards, dones, terminal_obs
