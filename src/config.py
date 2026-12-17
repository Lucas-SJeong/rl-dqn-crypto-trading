from dataclasses import dataclass, field
from typing import Tuple

# Discrete Action Space
BUY = 0
SELL = 1
HOLD = 2

# Encoded Portfolio Inventory States (symmetric, zero-centered)
NO_INVENTORY = 0.0    # Flat position
LONG_INVENTORY = 1.0  # Open long position (entered via BUY)
SHORT_INVENTORY = -1.0  # Open short position (entered via SELL)

# Default Binance symbols (long-history majors + original LRC/USDT)
DEFAULT_SYMBOLS: Tuple[str, ...] = (
    "BTC/USDT",
    "ETH/USDT",
    "BNB/USDT",
    "XRP/USDT",
    "LRC/USDT",
    "SOL/USDT",
)

BARS_PER_YEAR = {
    "1d": 365,
    "12h": 365 * 2,
    "6h": 365 * 4,
    "4h": 365 * 6,
    "2h": 365 * 12,
    "1h": 365 * 24,
}


@dataclass
class TDQNConfig:
    """Configuration for leak-free n-step Double Dueling TDQN (PyTorch)."""

    # MDP dimensions (13 stationary causal market features + 3 portfolio features)
    n_market_features: int = 13
    n_portfolio_features: int = 3
    n_actions: int = 3

    # Network & optimization
    hidden_units: int = 128
    dueling: bool = True
    double_dqn: bool = True
    layer_norm: bool = True
    dropout: float = 0.0
    alpha: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0

    # RL & n-step TD
    gamma: float = 0.99
    n_step_td: int = 3
    reward_mode: str = "dense"   # "dense" (MTM log-return - cost) or "sparse" (realized on close)
    reward_scale: float = 20.0   # Scales training rewards for Huber(delta=1); eval is always unscaled
    tau: float = 0.005           # Polyak soft target update rate (0 -> use target_sync_every)
    target_sync_every: int = 500

    # Exploration schedule (step-wise multiplicative decay with linear-friendly floor)
    epsilon_start: float = 1.0
    epsilon_decay: float = 0.9999  # applied per env-step update when > 0
    epsilon_min: float = 0.05
    epsilon_decay_steps: int = 0   # if > 0, linear decay from start to min over this many env transitions

    # Experience Replay Buffer
    batch_size: int = 256
    start_replay: int = 2000
    max_replay: int = 100_000
    updates_per_step: int = 1      # gradient updates per vectorized env step

    # Vectorized training
    num_envs: int = 16
    episode_len: int = 256
    total_env_steps: int = 150_000
    eval_every: int = 10_000
    min_val_trades: int = 5        # guard against selecting degenerate 0-trade checkpoint
    device: str = "auto"           # "auto", "cuda", "cpu"
    seed: int = 42

    # Market friction & execution
    fee_rate: float = 0.001        # one-way exchange fee (10 bps Binance spot standard)
    slippage_rate: float = 0.0002  # one-way slippage (2 bps)
    allow_short: bool = True
    hold_time_scale: float = 50.0
    pnl_scale: float = 0.10

    # Evaluation policy
    eval_policy: str = "greedy"    # "greedy" (masked argmax) or "softmax" (confidence-gated)
    trade_threshold: float = 0.0   # minimum masked Softmax prob when eval_policy == "softmax"
    softmax_temperature: float = 1.0

    # Data & preprocessing
    symbols: Tuple[str, ...] = field(default_factory=lambda: DEFAULT_SYMBOLS)
    timeframe: str = "1d"
    since_date: str = "2017-08-01"
    norm_window: int = 252         # trailing causal rolling z-score window (bars)
    z_clip: float = 5.0
    exchange_id: str = "binance"
    weights_path: str = "weights/tdqn.pt"

    @property
    def n_state(self) -> int:
        return self.n_market_features + self.n_portfolio_features

    @property
    def cost_rate(self) -> float:
        return self.fee_rate + self.slippage_rate
