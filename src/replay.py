"""Circular off-policy n-step replay buffer with exact terminal flushing."""

from collections import deque
from typing import Deque, List, Tuple

import numpy as np


class NStepReplayBuffer:
    """Stores raw (s_t, a_t, R_n, s_{t+n}, done_n, gamma_eff, next_mask) tuples.

    Unlike storing frozen on-policy scalar targets G, storing raw n-step transitions
    allows dynamic off-policy Double DQN target recomputation as Q-networks evolve.
    """

    def __init__(
        self,
        capacity: int,
        n_state: int,
        n_actions: int = 3,
        seed: int = 42,
    ) -> None:
        self.capacity = int(capacity)
        self.n_state = int(n_state)
        self.n_actions = int(n_actions)
        self.rng = np.random.default_rng(seed)

        self.states = np.zeros((self.capacity, self.n_state), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.n_state), dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.gammas = np.zeros(self.capacity, dtype=np.float32)
        self.next_masks = np.zeros((self.capacity, self.n_actions), dtype=bool)

        self.ptr = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward_n: float,
        next_state: np.ndarray,
        done: bool,
        gamma_eff: float,
        next_mask: np.ndarray,
    ) -> None:
        i = self.ptr
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward_n
        self.next_states[i] = next_state
        self.dones[i] = 1.0 if done else 0.0
        self.gammas[i] = 0.0 if done else gamma_eff
        self.next_masks[i] = next_mask

        self.ptr = (i + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample(
        self, batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
            self.gammas[idx],
            self.next_masks[idx],
        )


class NStepAccumulator:
    """Per-environment n-step transition accumulator that flushes all tail steps on done."""

    def __init__(self, num_envs: int, n_step: int, gamma: float) -> None:
        self.num_envs = int(num_envs)
        self.n_step = max(1, int(n_step))
        self.gamma = float(gamma)
        self.gamma_n = self.gamma ** self.n_step
        self.queues: List[Deque[Tuple[np.ndarray, int, float, np.ndarray, bool, np.ndarray]]] = [
            deque() for _ in range(self.num_envs)
        ]

    def _emit_front(
        self,
        q: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool, np.ndarray]],
        buffer: NStepReplayBuffer,
    ) -> None:
        r_sum = 0.0
        g = 1.0
        for _, _, r, _, _, _ in q:
            r_sum += g * r
            g *= self.gamma
        s0, a0, _, _, _, _ = q[0]
        _, _, _, s_last, done_last, mask_last = q[-1]
        gamma_eff = 0.0 if done_last else g
        buffer.push(s0, a0, r_sum, s_last, done_last, gamma_eff, mask_last)
        q.popleft()

    def add_batch(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray,
        next_masks: np.ndarray,
        buffer: NStepReplayBuffer,
    ) -> None:
        for e in range(self.num_envs):
            q = self.queues[e]
            q.append(
                (
                    states[e].copy(),
                    int(actions[e]),
                    float(rewards[e]),
                    next_states[e].copy(),
                    bool(dones[e]),
                    next_masks[e].copy(),
                )
            )
            if len(q) >= self.n_step:
                self._emit_front(q, buffer)
            if dones[e]:
                while q:
                    self._emit_front(q, buffer)
