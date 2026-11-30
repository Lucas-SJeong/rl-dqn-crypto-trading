"""TDQN Agent: inventory-masked policies, experience replay buffer, and Q-network pair."""

from collections import deque
from pathlib import Path
import random
from typing import Deque, Sequence, Tuple

import numpy as np
from tensorflow.keras import backend as K

from .config import (
    BUY,
    HOLD,
    LONG_INVENTORY,
    SELL,
    SHORT_INVENTORY,
    TDQNConfig,
)
from .model import build_dqn, recall_q_values, softmax, tie_breaking_argmax


class TDQNAgent:
    """Deep Q-Network agent with online/target networks and circular replay memory.

    Implements:
        - Inventory-masked decaying epsilon-greedy behavior policy (training)
        - Inventory-masked Softmax confidence-thresholded execution policy (evaluation)
        - Circular Experience Replay buffer for mini-batch n-step TD updates
        - Episodic hard target network synchronization (theta^- <- theta)
    """

    def __init__(self, config: TDQNConfig) -> None:
        self.config = config
        self.epsilon: float = config.epsilon_start
        self.step_count: int = 0
        self.replay_memory: Deque[Tuple[Sequence[float], int, float]] = deque(
            maxlen=config.max_replay
        )

        K.clear_session()
        self.online_net = build_dqn(
            n_state=config.n_state,
            n_actions=config.n_actions,
            hidden_units=config.hidden_units,
            learning_rate=config.alpha,
        )
        self.target_net = build_dqn(
            n_state=config.n_state,
            n_actions=config.n_actions,
            hidden_units=config.hidden_units,
            learning_rate=config.alpha,
        )
        self.sync_target_network()

    def sync_target_network(self) -> None:
        """Copy online Q-network parameters theta into the target network theta^-."""
        self.target_net.set_weights(self.online_net.get_weights())

    def load_weights(self, path: str) -> bool:
        """Load pretrained weights into both online and target networks if available."""
        weights_file = Path(path)
        if not weights_file.exists():
            return False
        self.online_net.load_weights(str(weights_file))
        self.target_net.load_weights(str(weights_file))
        return True

    def save_weights(self, path: str) -> None:
        """Persist online Q-network weights to disk."""
        weights_file = Path(path)
        weights_file.parent.mkdir(parents=True, exist_ok=True)
        self.online_net.save_weights(str(weights_file))

    def select_training_action(self, state: Sequence[float]) -> int:
        """Select a training action via inventory-masked decaying epsilon-greedy policy.

        Valid actions by inventory state:
            - LONG_INVENTORY  -> {SELL, HOLD}
            - SHORT_INVENTORY -> {BUY, HOLD}
            - NO_INVENTORY    -> {BUY, SELL, HOLD}
        """
        if self.step_count > 0 and self.epsilon > self.config.epsilon_min:
            self.epsilon = max(
                self.config.epsilon_min,
                self.epsilon * self.config.epsilon_decay,
            )
        self.step_count += 1

        inventory = state[10]

        # Exploration branch
        if np.random.rand() < self.epsilon:
            if inventory == LONG_INVENTORY:
                return int(np.random.choice([SELL, HOLD]))
            if inventory == SHORT_INVENTORY:
                return int(np.random.choice([BUY, HOLD]))
            return int(np.random.choice([BUY, SELL, HOLD]))

        # Exploitation branch
        q_values = recall_q_values(self.online_net, np.asarray(state), self.config.n_state)
        if inventory == LONG_INVENTORY:
            return SELL if q_values[SELL] > q_values[HOLD] else HOLD
        if inventory == SHORT_INVENTORY:
            return BUY if q_values[BUY] > q_values[HOLD] else HOLD
        return tie_breaking_argmax(q_values)

    def select_trade_action(self, state: Sequence[float], threshold: float) -> int:
        """Select an evaluation action via Softmax probability confidence gating.

        Applies pi(a|s) = softmax(Q(s, .)) and executes a directional entry/exit
        only when the top legal action exceeds the confidence threshold.
        """
        inventory = state[10]
        q_values = recall_q_values(self.online_net, np.asarray(state), self.config.n_state)
        pi = softmax(q_values)

        if inventory == LONG_INVENTORY:
            if pi[SELL] > pi[HOLD] and pi[SELL] > threshold:
                return SELL
            return HOLD

        if inventory == SHORT_INVENTORY:
            if pi[BUY] > pi[HOLD] and pi[BUY] > threshold:
                return BUY
            return HOLD

        # Flat position (NO_INVENTORY): enter long or short only above confidence threshold
        if pi[BUY] > pi[SELL] and pi[BUY] > threshold:
            return BUY
        if pi[SELL] > pi[BUY] and pi[SELL] > threshold:
            return SELL
        return HOLD

    def remember(self, state: Sequence[float], action: int, target_return: float) -> None:
        """Store an (s_tau, a_tau, G_{tau:tau+n}) experience tuple in the replay buffer."""
        self.replay_memory.append((list(state), int(action), float(target_return)))

    def replay_update(self) -> None:
        """Sample a uniform mini-batch from replay memory and perform one MSE gradient step."""
        if len(self.replay_memory) <= self.config.start_replay:
            return

        batch_size = min(self.config.batch_size, len(self.replay_memory))
        batch = random.sample(self.replay_memory, batch_size)

        states = np.zeros((batch_size, self.config.n_state), dtype=np.float32)
        actions = []
        returns = []

        for idx, (state, action, g_target) in enumerate(batch):
            states[idx] = state
            actions.append(action)
            returns.append(g_target)

        targets = self.online_net.predict(states, verbose=0)
        for idx in range(batch_size):
            targets[idx][actions[idx]] = returns[idx]

        self.online_net.fit(states, targets, epochs=1, batch_size=batch_size, verbose=0)
