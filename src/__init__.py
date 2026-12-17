"""Trading Deep Q-Network (TDQN) package — leak-free PyTorch n-step Double Dueling DQN."""

from .agent import TDQNAgent, seed_everything
from .config import (
    BARS_PER_YEAR,
    BUY,
    DEFAULT_SYMBOLS,
    HOLD,
    LONG_INVENTORY,
    NO_INVENTORY,
    SELL,
    SHORT_INVENTORY,
    TDQNConfig,
)
from .data_preprocessing import AssetArray, FEATURE_COLUMNS
from .model import QNetwork, masked_softmax

__all__ = [
    "AssetArray",
    "BARS_PER_YEAR",
    "BUY",
    "DEFAULT_SYMBOLS",
    "FEATURE_COLUMNS",
    "HOLD",
    "LONG_INVENTORY",
    "NO_INVENTORY",
    "QNetwork",
    "SELL",
    "SHORT_INVENTORY",
    "TDQNAgent",
    "TDQNConfig",
    "masked_softmax",
    "seed_everything",
]
