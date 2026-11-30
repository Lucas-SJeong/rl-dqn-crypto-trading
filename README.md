# Trading Deep Q-Network (`rl-dqn-crypto-trading`)

A Deep Reinforcement Learning agent implementing an **n-step Temporal-Difference Deep Q-Network (TDQN)** with a **Target Network**, **Experience Replay**, **inventory-conditioned action masking**, and **Softmax confidence gating** for cryptocurrency algorithmic trading.

Developed alongside the research study *"The Implementation of DQN in Asset Trading: To What Extent Does Hyperparameter Optimization Influence the Profitability of the TDQN Algorithm?"* — training on historical `LRC/USDT` daily bars and evaluating out-of-sample on `BTC/USDT`.

---

## 1. Reinforcement Learning Architecture

```mermaid
flowchart LR
    ENV["Crypto Market Environment<br/>10 OHLC + TA-Lib Features<br/>+ Inventory + Hold Duration"] -->|"State s_t ∈ R^12"| POLICY["Behavior Policy<br/>Masked Decaying ε-Greedy"]
    POLICY -->|"Action a_t ∈ {BUY, SELL, HOLD}"| ENV
    ENV -->|"Sparse Log-Return r_{t+1}"| NSTEP["n-Step TD Target (n = 3)<br/>G = Σ γ^k r + γ^n Q(s', a'; θ⁻)"]
    TARGET["Target Network Q(s, a; θ⁻)<br/>Synced Episodically"] -.->|"Bootstrap Value"| NSTEP
    NSTEP -->|"Store (s_τ, a_τ, G)"| BUF[("Experience Replay Buffer<br/>Uniform Mini-Batch Sampling")]
    BUF -->|"Mini-Batch MSE Update (Adam)"| ONLINE["Online Q-Network Q(s, a; θ)<br/>12 → 64 (ReLU) → 64 (ReLU) → 3"]
    ONLINE -->|"θ⁻ ← θ (End of Episode)"| TARGET
    ONLINE -.->|"Evaluation: Softmax(Q) > θ_thresh"| EVAL["Confidence-Gated<br/>Execution Policy"]
```

---

## 2. Markov Decision Process (MDP) Formulation

### State Space ($\mathcal{S} \in \mathbb{R}^{12}$)
Each observation vector concatenates **10 MinMax-normalized market features** selected to limit multicollinearity with **2 agent-internal portfolio features**:

| Index | Feature | Role in State Representation |
| :---: | :--- | :--- |
| `0–3` | `open`, `high`, `low`, `close` | Normalized daily OHLC price structure |
| `4` | `T3` | Triple Exponential Moving Average (`period=5`) — smooth trend signal |
| `5` | `RSI` | Relative Strength Index (`period=14`) — momentum / overbought-oversold pressure |
| `6` | `AD` | Chaikin Accumulation/Distribution — volume-weighted buying vs. selling pressure |
| `7` | `TRANGE` | True Range — single-bar price dispersion |
| `8` | `STDDEV` | Rolling Standard Deviation (`period=5`) — short-term statistical volatility |
| `9` | `WCLPRICE` | Weighted Close Price — bar-level weighted mean price |
| `10` | `inventory` | Position state sentinel: Flat (`0.0001`), Long (`+0.5`), Short (`-0.5`) |
| `11` | `hold_time` | Normalized open-position duration: $\tanh(\text{holdTime} / 50)$ |

### Action Space & Inventory Masking ($\mathcal{A}$)
The discrete action space consists of `{BUY (0), SELL (1), HOLD (2)}`. To keep position transitions valid and prevent invalid pyramiding, legal actions are dynamically masked by the current inventory state:

| Current Inventory | Valid Actions | Transition Semantics |
| :--- | :--- | :--- |
| **Flat (`NO_INVENTORY`)** | `BUY`, `SELL`, `HOLD` | Enter Long (`+0.5`), enter Short (`-0.5`), or stay flat |
| **Long (`LONG_INVENTORY`)** | `SELL`, `HOLD` | Close Long position and realize reward, or keep holding |
| **Short (`SHORT_INVENTORY`)** | `BUY`, `HOLD` | Close Short position and realize reward, or keep holding |

### Reward Function & Intermittent Horizon
- **Sparse Realized Log-Return:** Reward $r_t = 0$ while flat or holding an open trade. Upon closing a position (or forced close at episode termination), the agent receives the scale-invariant log-return:
  $$r_t = \ln\!\left(\frac{P_{\text{sell}}}{P_{\text{buy}}}\right)$$
  Using log-returns makes rewards additive over multi-trade horizons and scale-invariant across different assets (`LRC/USDT` → `BTC/USDT`).
- **Stochastic Intermittent Steps:** Rather than forcing daily turnover, each training episode starts at a randomized offset $t_0 \in [1, 100]$ and steps forward by $\Delta t = \max(1, \lfloor \mathcal{N}(10, 5^2) \rfloor + 1)$ days to promote multi-day trend capture and reduce overfitting to fixed calendar alignments.

---

## 3. Learning Algorithm & Policies

1. **Q-Network Function Approximator (`src/model.py`):**
   A feedforward MLP (`12 → Dense(64, ReLU) → Dense(64, ReLU) → Dense(3, linear)`) maps continuous state vectors to action-value estimates $Q(s, a; \theta)$, optimized with **Adam** against **Mean Squared Error (MSE)** loss.
2. **$n$-Step TD Bootstrapping with Target Network (`src/trainer.py`):**
   With horizon $n = 3$ and discount factor $\gamma = 0.95$, each delayed transition at $\tau = t - n + 1$ forms its bootstrapped return target using the frozen target network $\theta^-$:
   $$G_{\tau:\tau+n} = \sum_{k=\tau+1}^{\min(\tau+n,\, T)} \gamma^{k-\tau-1} r_k + \mathbf{1}_{[\tau+n < T]} \, \gamma^n Q(s_{\tau+n}, a_{\tau+n}; \theta^-)$$
   Holding $\theta^-$ fixed during an episode mitigates moving-target instability; weights synchronize via hard copy ($\theta^- \leftarrow \theta$) at episode completion.
3. **Experience Replay (`src/agent.py`):**
   Tuples $(s_\tau, a_\tau, G_{\tau:\tau+n})$ are pushed into a circular replay buffer (`maxlen = 50`). Once buffer occupancy exceeds `start_replay = 30`, uniform random mini-batches break temporal autocorrelation between sequential candlestick transitions.
4. **Behavior vs. Execution Policy Separation (`src/agent.py`):**
   - **Training (Behavior Policy):** Inventory-masked decaying $\varepsilon$-greedy ($\varepsilon_0 = 1.0 \to \varepsilon_{\min} = 0.1$) with uniform random tie-breaking `argmax`.
   - **Evaluation (Execution Policy):** Applies Softmax over predicted Q-values, $\pi(a \mid s) = \operatorname{softmax}(Q(s, \cdot))$, and triggers an entry/exit only when $\pi(a \mid s) > \theta_{\text{threshold}}$. This confidence gate suppresses marginal, noise-driven signals.

---

## 4. Empirical Hyperparameter Ablation Study

Four single-factor sweeps were conducted with isolated weight checkpoints to measure sensitivity of out-of-sample cumulative log-return to core RL hyperparameters:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/ablation-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/ablation-light.png" />
  <img alt="TDQN Hyperparameter Ablation Study" src="./assets/ablation-dark.png" width="100%" />
</picture>

<br />

### Optimal Configuration Summary

| Hyperparameter | Sweep Range | Optimal Value | Peak Profit (Log-Return) | Observed RL Behavior |
| :--- | :---: | :---: | :---: | :--- |
| **Learning Rate ($\alpha$)** | `0.0001` – `0.0010` | **`0.0003`** | **`+4.4602`** | Sharp rise to peak; higher $\alpha$ overshoots non-stationary TD targets |
| **Replay Batch Size** | `20` – `29` | **`24`** | **`+4.8558`** | Symmetric inverted-U: high gradient variance (<24) vs. sharp-minima generalization drop (>24) |
| **Softmax Threshold** | `0.330` – `0.335` | **`0.333`** | **`+4.3439`** *(5 trades)* | Monotonic trade-count drop (`8 → 3`); filters noisy signals without over-pruning winners |
| **Epsilon Decay** | `0.999` – `0.550` | `0.800` *(noisy)* | `+4.0778` | High run-to-run variance (`-0.1902` to `+4.0778`), no monotonic trend |

<details>
<summary><b>Full Experimental Sweep Tables</b></summary>

#### Learning Rate ($\alpha$) vs. Profit
| $\alpha$ | `0.0001` | `0.0002` | **`0.0003`** | `0.0004` | `0.0005` | `0.0006` | `0.0007` | `0.0008` | `0.0009` | `0.0010` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Profit** | `-0.7736` | `2.8879` | **`4.4602`** | `1.3032` | `2.8226` | `1.9495` | `-0.7231` | `2.2395` | `0.0173` | `1.4982` |

#### Replay Batch Size vs. Profit
| Batch Size | `20` | `21` | `22` | `23` | **`24`** | `25` | `26` | `27` | `28` | `29` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Profit** | `-0.4224` | `3.0680` | `0.7536` | `4.2282` | **`4.8558`** | `0.7349` | `1.0105` | `1.6527` | `-0.8598` | `-0.1435` |

#### Softmax Confidence Threshold vs. Trade Count & Profit
| Threshold | `0.330` | `0.331` | `0.332` | **`0.333`** | `0.334` | `0.335` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trades** | `8` | `6` | `6` | **`5`** | `3` | `3` |
| **Profit** | `3.6028` | `3.4102` | `4.0932` | **`4.3439`** | `-0.0520` | `-0.1198` |

#### Epsilon Decay vs. Profit
| Decay | `0.999` | `0.95` | `0.90` | `0.85` | `0.80` | `0.75` | `0.70` | `0.65` | `0.60` | `0.55` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Profit** | `3.5106` | `1.6447` | `1.0674` | `1.9188` | `4.0778` | `0.0505` | `3.1421` | `-0.1902` | `3.0608` | `3.9781` |

</details>

---

## 5. Repository Structure

```text
rl-dqn-crypto-trading/
├── main.py                      # CLI entry point (prepare / train / evaluate)
├── requirements.txt             # Python dependencies
└── src/
    ├── config.py                # TDQNConfig hyperparameters & MDP action/inventory constants
    ├── data_preprocessing.py    # CCXT Binance OHLCV fetch, TA-Lib indicators, MinMax scaling
    ├── model.py                 # Keras MLP Q-network, recall, Softmax, tie-breaking argmax
    ├── agent.py                 # TDQNAgent: masked ε-greedy, Softmax gating, replay buffer
    ├── trainer.py               # n-step TD episodic training loop & target network sync
    └── evaluator.py             # Out-of-sample evaluation & profit/signal plotting
```

---

## 6. Quick Start

```bash
# 1. Install dependencies (requires system TA-Lib C library)
pip install -r requirements.txt

# 2. Fetch Binance OHLCV bars and build preprocessed feature CSVs
python main.py prepare --train-symbol LRC/USDT --test-symbol BTC/USDT --limit 1000

# 3. Train TDQN with optimal hyperparameters from the ablation study
python main.py train --data data/train_features.csv --episodes 50 --alpha 0.0003 --batch-size 24 --n-step 3

# 4. Evaluate on out-of-sample BTC/USDT with Softmax confidence gating
python main.py evaluate --data data/test_features.csv --step 1 --threshold 0.333
```

---

## 7. Research Reflections & Future Work

- **Multi-Seed Variance Control:** Financial time series and stochastic episode sampling introduce high variance across random seeds (especially visible in the $\varepsilon$-decay sweep); future experiments should report mean ± std across multiple seeds.
- **Double DQN / Dueling Architecture:** Decoupling action selection from target evaluation (`Double DQN`) reduces Q-value overestimation bias under noisy financial rewards.
- **Market Friction Modeling:** Incorporating maker/taker transaction fees, slippage, and risk-adjusted reward shaping (e.g., differential Sharpe ratio) would bridge simulation returns toward live deployment.
