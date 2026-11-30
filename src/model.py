"""Deep Q-Network (MLP function approximator) and action-value utilities."""

import numpy as np
from tensorflow.keras import Input, optimizers
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential


def build_dqn(
    n_state: int = 12,
    n_actions: int = 3,
    hidden_units: int = 64,
    learning_rate: float = 0.0003,
) -> Sequential:
    """Build a 2-hidden-layer MLP Q-Network approximating Q(s, a; theta).

    Architecture:
        Input(n_state) -> Dense(64, ReLU) -> Dense(64, ReLU) -> Dense(n_actions, linear)
    Loss:
        Mean Squared Error (MSE) against bootstrapped n-step TD targets.
    Optimizer:
        Adam with configurable learning rate (alpha).
    """
    model = Sequential(
        [
            Input(shape=(n_state,)),
            Dense(hidden_units, activation="relu"),
            Dense(hidden_units, activation="relu"),
            Dense(n_actions, activation="linear"),
        ]
    )
    optimizer = optimizers.Adam(learning_rate=learning_rate)
    model.compile(loss="mse", optimizer=optimizer)
    return model


def recall_q_values(model: Sequential, state: np.ndarray, n_state: int = 12) -> np.ndarray:
    """Evaluate Q(s, .) for a single 1D state vector."""
    batch = np.reshape(state, (1, n_state))
    return model.predict(batch, verbose=0)[0]


def tie_breaking_argmax(values: np.ndarray) -> int:
    """Return an index achieving the maximum value, breaking ties uniformly at random."""
    arr = np.asarray(values)
    max_val = np.max(arr)
    indices = np.where(arr == max_val)[0]
    return int(np.random.choice(indices))


def softmax(q_values: np.ndarray) -> np.ndarray:
    """Numerically stable Softmax mapping Q-values to action confidence probabilities."""
    shifted = np.asarray(q_values, dtype=np.float64) - np.max(q_values)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)
