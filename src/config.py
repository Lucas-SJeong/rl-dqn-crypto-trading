from dataclasses import dataclass

# Discrete Action Space
BUY = 0
SELL = 1
HOLD = 2

# Encoded Portfolio Inventory States (feature index 10)
NO_INVENTORY = 0.0001  # Small non-zero sentinel representing a flat position
LONG_INVENTORY = 0.5   # Open long position (entered via BUY)
SHORT_INVENTORY = -0.5  # Open short position (entered via SELL)


@dataclass
class TDQNConfig:
    """Hyperparameters and MDP settings for the Trading Deep Q-Network (TDQN).

    Default values reflect the optimal hyperparameter configuration identified
    in the empirical ablation study (IB Extended Essay).
    """

    # MDP dimensions
    n_state: int = 12   # 10 market/technical features + inventory + normalized hold time
    n_actions: int = 3  # BUY, SELL, HOLD

    # Q-Learning & n-step TD parameters
    alpha: float = 0.0003        # Adam learning rate (peak profit in LR sweep)
    gamma: float = 0.95          # Discount factor
    n_step_td: int = 3           # Multi-step TD return horizon (n = 3)
    hidden_units: int = 64       # Neurons per hidden Dense layer

    # Exploration schedule (training behavior policy)
    epsilon_start: float = 1.0
    epsilon_decay: float = 0.999
    epsilon_min: float = 0.1

    # Experience Replay Buffer
    batch_size: int = 24         # Mini-batch size (peak profit in batch sweep)
    start_replay: int = 30       # Minimum buffer size before gradient updates begin
    max_replay: int = 50         # Circular replay buffer capacity

    # Evaluation policy (Softmax confidence gating)
    trade_threshold: float = 0.333  # Minimum Softmax probability to trigger an entry/exit

    # Stochastic intermittent trading interval during training
    step_mean: float = 10.0
    step_std: float = 5.0
    hold_time_scale: float = 50.0

    # Data & checkpoint paths
    train_symbol: str = "LRC/USDT"
    test_symbol: str = "BTC/USDT"
    timeframe: str = "1d"
    ohlcv_limit: int = 1000
    warmup_bars: int = 30
    weights_path: str = "weights/tdqn.weights.h5"
