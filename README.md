# Trading Deep Q-Network (`rl-dqn-crypto-trading`)

A PyTorch **off-policy $n$-step Double Dueling DQN** agent for cryptocurrency algorithmic trading with **strictly causal market features**, **inventory-conditioned action masking**, **masked Softmax confidence gating**, and **multi-seed / walk-forward statistical evaluation**.

Trained and evaluated on paginated Binance historical OHLCV bars (**2017-08 to 2026-12**, 6 assets, `1d` and `4h`, **124,074 bars total**) across **298 independent training runs** (**50.32M environment transitions**) with explicit transaction friction, bootstrap confidence intervals, and hypothesis tests against `Buy & Hold`, classical momentum, and turnover-matched random baselines.

---

## 1. Key Findings (Summary)

At realistic retail spot friction (**12 bps/side** = 10 bps fee + 2 bps slippage; 24 bps round-trip) over the strictly held-out **2024-07 to 2026-12** cycle (covering the 2024 rally, 2025 chop, and 2026 bear market):

- **Daily (`1d`) learns statistically significant directional alpha — even zero-shot across assets:**
  - **Multi-asset Long/Short (`n = 15` seeds, ~1,065 trades/seed):** Annualized Sharpe **`+0.139 ± 0.211`** (95% CI `[+0.037, +0.244]`, $p = 0.023$ vs. 0), beating `Buy & Hold` (`-0.120`, $p = 3.1 \times 10^{-4}$) and turnover-matched `Random` (`-0.393`, ~1,067 trades, Welch $p = 3.6 \times 10^{-8}$). Pooling all **`n = 23`** independent base-config seeds across Phases 1–2 yields Sharpe **`+0.172 ± 0.328`** (`[+0.035, +0.297]`, $p = 0.020$, 69.6% positive).
  - **Cross-asset transfer (trained on 5 altcoins, tested on unseen future `BTC/USDT`, `n = 15`):** Sharpe **`+0.578`** at 0 bps ($p = 4.3 \times 10^{-4}$), **`+0.365`** at 5 bps ($p = 0.0084$), and **`+0.066`** at 12 bps vs. turnover-matched `Random` **`-0.675`** ($p = 5.7 \times 10^{-6}$).
- **Transaction costs & turnover are the dominant bottleneck:** At 0 bps (`1d`), TDQN (`+0.470`) edges out `Momentum(20)` (`+0.435`). At 12 bps, high turnover (~1,065 vs. 379 trades) drags TDQN's mean log-return from `+0.301` down to `-0.125`, trailing `Momentum(20)` (`+0.319`) and `Momentum(60)` (`+0.847`, 210 trades).
- **4-hour (`4h`) fails even without fees:** With the same 13 short-horizon indicators, `4h` Multi-Asset L/S achieves Sharpe **`-0.188`** at 0 bps ($p = 2.2 \times 10^{-4}$) and **`-1.125`** at 12 bps (~3,168 trades), indistinguishable from turnover-matched `Random` (`-1.160`, $p = 0.745$).
- **Expanding-window walk-forward (`1d`, 2023–2026, 32 seed-folds):** Pooled Sharpe **`+0.279 ± 0.561`** ($p = 0.0085$ vs. 0) vs. `Buy & Hold` (`+0.244`) and matched `Random` (`-0.416`), outperforming matched random in all 4 years ($p \lt 0.001$ in 2023, 2024, and 2025).
- **Multi-seed ablation corrects single-seed illusions:** Batch size is a flat plateau (ANOVA $p = 0.938$), whereas exploration decay is the only single axis with a statistically significant omnibus effect on held-out test Sharpe (ANOVA $p = 0.016$, Kruskal-Wallis $p = 0.022$). **Dense mark-to-market rewards** eliminate short-liquidation wipeouts observed in **5/8** sparse-reward seeds.

---

## 2. Architecture & MDP Formulation

```mermaid
flowchart LR
    ENV["Vectorized Market Env (B = 32)<br/>13 Causal Z-Scored Features<br/>+ Inventory + Hold + Unrealized PnL"] -->|"State s_t in R^16"| POLICY["Behavior Policy<br/>Masked ε-Greedy"]
    POLICY -->|"Action a_t in {BUY, SELL, HOLD}"| ENV
    ENV -->|"Raw-Close Log-Return - Cost"| NSTEP["n-Step Accumulator (n = 3)<br/>Flushes all tail transitions"]
    NSTEP -->|"Store (s, a, R_n, s', done, γ^k, mask)"| BUF[("Circular Replay Buffer<br/>Capacity 100k–150k")]
    BUF -->|"Mini-Batch Huber Update (AdamW)"| ONLINE["Online Dueling Q-Net<br/>16 → LN/SiLU(128)×2 → V + A"]
    ONLINE -->|"Polyak Soft Update (τ = 0.005)"| TARGET["Target Q-Net<br/>Double DQN Evaluation"]
    TARGET -.->|"Q_target(s', argmax Q_online)"| ONLINE
    ONLINE -.->|"Eval: Greedy or Masked Softmax > θ"| EVAL["Fast NumPy Backtester<br/>Exact 1× Un-Rebalanced PnL"]
```

### State Space ($\mathcal{S} \subset \mathbb{R}^{16}$)
Every market feature is **stationary**, **scale-invariant**, and standardized via a **strictly trailing causal rolling z-score** (clipped to $[-5, 5]$; window $W = 180$ bars for `1d`, $W = 360$ bars for `4h`) so row $t$ depends strictly on bars $\le t$ (verified by unit test against future perturbations to `1e-12`):

| Index | Feature | Definition (TA-Lib / OHLCV) |
| :---: | :--- | :--- |
| `0` | `ret_1` | $\ln(C_t / C_{t-1})$ |
| `1–3` | `open_rel`, `high_rel`, `low_rel` | $\ln(O_t / C_t)$, $\ln(H_t / C_t)$, $\ln(L_t / C_t)$ |
| `4` | `t3_rel` | $\ln(\mathrm{T3}_5(C)_t / C_t)$ |
| `5` | `rsi` | $(\mathrm{RSI}_{14}(C)_t - 50) / 50$ |
| `6` | `ad_chg` | $`\Delta \mathrm{AD}_t / \mathrm{MA}_{20}(\lvert \Delta \mathrm{AD} \rvert)`$ |
| `7–8` | `trange_rel`, `stddev_rel` | $\mathrm{TRANGE}_t / C_t$, $\mathrm{STDDEV}_5(C)_t / C_t$ |
| `9` | `wcl_rel` | $\ln(\mathrm{WCLPRICE}_t / C_t)$ |
| `10–12` | `ret_5`, `ret_20`, `vol_ratio` | $\ln(C_t / C_{t-5})$, $\ln(C_t / C_{t-20})$, $\ln(\sigma_5 / \sigma_{20})$ |
| `13` | `inventory` | Flat (`0.0`), Long (`+1.0`), Short (`-1.0`) |
| `14` | `hold_time` | $\tanh(\text{hold bars} / 50)$ |
| `15` | `unrealized_pnl` | $\tanh(\text{gross return} / 0.10)$ while in a position, else `0.0` |

### Action Masking & Execution
Discrete actions $\lbrace \text{BUY}, \text{SELL}, \text{HOLD} \rbrace$ are masked by current inventory (no pyramiding; single-step exit to flat). On the terminal bar, new entries are blocked and open positions are force-closed.

### Exact Raw-Price Reward & Learning Target
Rewards and backtest equity are computed exclusively from **raw unscaled close prices** with explicit one-way friction $c = \text{fee} + \text{slippage}$ (default $c = 0.0012$). Defining 1× un-rebalanced mark-to-market equity multiple $m(P) = \max(10^{-4}, 1 + q_t (P / P_{\text{entry}} - 1))$ for position $q_t \in \lbrace -1, +1 \rbrace$:

```math
r_t^{\text{dense}} = \mathbf{1}_{[q_t \neq 0]} \ln\!\left(\frac{m(P_{t+1})}{m(P_t)}\right) + \mathbf{1}_{[\text{trade}_t]} \ln(1 - c)
```

This telescopes identically to realized sparse log-return on every closed trade for both long and 1× isolated short positions while providing immediate per-bar credit assignment. Training uses **Double DQN** with masked legal next-action selection, `SmoothL1Loss`, gradient clipping (`5.0`), and Polyak target updates ($\tau = 0.005$):

```math
y_t = R_{t:t+k} + (1 - d_{t+k}) \, \gamma^k \, Q\!\left(s_{t+k},\; \arg\max_{a \in \mathcal{A}(s_{t+k})} Q(s_{t+k}, a; \theta);\; \theta^-\right)
```

For evaluation, the agent runs either masked greedy $\arg\max$ or masked Softmax confidence gating over legal actions $\pi(a \mid s) = \mathrm{softmax}(Q(s, \cdot))$, executing a directional trade only when it is the top legal action and $\pi(a \mid s) \gt \theta$.

---

## 3. Experimental Protocol & Dataset

- **Dataset (`Binance` spot, paginated via CCXT):** `BTC/USDT`, `ETH/USDT`, `BNB/USDT`, `XRP/USDT`, `SOL/USDT`, and `LRC/USDT` (the original study's training symbol, included up to its last traded bar on **`2026-04-01`** to reduce survivorship bias; still-open final candles are dropped).
  - `1d`: **17,734 bars** (`2017-08-17` – `2026-12-16`)
  - `4h`: **106,340 bars** (`2017-08-17` – `2026-12-17`)
- **Primary chronological split (strictly disjoint across all assets):**
  - Train: `< 2023-07-01` (`1d`: 9,185 bars; `4h`: 60,056 bars after causal warmup)
  - Validation (checkpoint selection only): `2023-07-01` – `2024-06-30` (`1d`: 2,196; `4h`: 13,176)
  - Held-Out Test: `2024-07-01` – `2026-12-16/17` (`1d`: 5,135; `4h`: 30,810)
- **Checkpointing:** Both `best_val` (highest validation Sharpe with minimum-trade guard) and `final` checkpoints are evaluated on test to detect validation overfitting.
- **Baselines:** `Buy & Hold`, `Momentum(20)`, `Momentum(60)`, uniform masked `Random` (100–200 Monte Carlo trials), and **turnover-matched `Random`** (matching each setup's mean trade count to isolate directional alpha from fee drag).
- **Statistics:** Annualized Sharpe ($\sqrt{365}$ for `1d`, $\sqrt{2190}$ for `4h`), 10,000-resample bootstrap 95% CI, two-sided one-sample $t$-test, Wilcoxon signed-rank test, Welch two-sample $t$-test vs. matched random, and Holm-Bonferroni correction across ablation sweeps and walk-forward folds.

---

## 4. Primary Out-of-Sample Results (`2024-07` – `2026-12`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/primary-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/primary-light.png" />
  <img alt="TDQN Primary Held-Out OOS Evaluation" src="./assets/primary-dark.png" width="100%" />
</picture>

<br />

### Multi-Seed Performance at 12 bps/side (`best_val` checkpoint, greedy policy)

| Setup (`n` seeds) | TDQN Sharpe (95% CI) | TDQN Log-Ret | MDD | Mean Trades | `@0 bps` Sharpe | `@5 bps` Sharpe | B&H Sharpe | Mom(20 / 60) | Matched Rand | $p$ (vs. Rand) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1d` Multi L/S** (`15`) | **`+0.139`** `[+0.037, +0.244]` | `-0.125` | `63.1%` | `1,065` | **`+0.470`** | **`+0.332`** | `-0.120` | `+0.319` / `+0.847` | `-0.393` | `3.6e-8` |
| **`1d` Multi L/O** (`10`) | `+0.000` `[-0.144, +0.149]` | `-0.212` | `58.3%` | `752` | `+0.284` | `+0.166` | `-0.120` | `-0.016` / `+0.532` | `-0.368` | `0.0011` |
| **`1d` Cross `BTC`** (`15`) | `+0.066` `[-0.144, +0.275]` | `-0.137` | `59.7%` | `208` | **`+0.578`** | **`+0.365`** | `-0.075` | `+0.148` / `+0.915` | `-0.675` | `5.7e-6` |
| **`4h` Multi L/S** (`12`) | `-1.125` `[-1.312, -0.939]` | `-2.067` | `87.2%` | `3,168` | `-0.188` | `-0.578` | `-0.088` | `-0.624` / `+0.129` | `-1.160` | `0.745` |
| **`4h` Multi L/O** (`10`) | `-0.768` `[-0.982, -0.567]` | `-1.101` | `75.4%` | `2,115` | `+0.018` | `-0.309` | `-0.088` | `-0.683` / `-0.013` | `-0.866` | `0.402` |
| **`4h` Cross `BTC`** (`12`) | `-1.532` `[-1.965, -1.105]` | `-1.751` | `85.0%` | `521` | `-0.290` | `-0.807` | `-0.064` | `-0.856` / `-0.361` | `-1.473` | `0.808` |

<details>
<summary><b>Per-Asset Breakdown (1d Multi-Asset L/S, n = 15, 12 bps/side) &amp; Checkpoint Check</b></summary>

| Asset (Test Bars) | TDQN Sharpe (mean ± std) | TDQN Log-Ret | Mean Trades | B&H Sharpe | B&H Log-Ret |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BTC/USDT` (899) | `-0.145 ± 0.37` | `-0.338` | `197` | `-0.075` | `-0.359` |
| `ETH/USDT` (899) | **`+0.246 ± 0.75`** | `-0.094` | `187` | `-0.211` | `-0.931` |
| `BNB/USDT` (899) | `-0.638 ± 0.40` | `-0.913` | `180` | `+0.024` | `-0.295` |
| `XRP/USDT` (899) | **`+0.814 ± 0.51`** | **`+0.803`** | `175` | `+0.610` | `+0.428` |
| `LRC/USDT` (640, delisted `2026-04-01`) | **`+0.303 ± 0.76`** | `-0.106` | `137` | `-0.921` | `-2.246` (`-89.4%`) |
| `SOL/USDT` (899) | **`+0.253 ± 0.31`** | `-0.106` | `190` | `-0.145` | `-0.998` |

- **`best_val` vs. `final` checkpoint:** On `4h`, `best_val` consistently prevented overfitting (`-1.125` vs. `-1.346` for Multi L/S; `-1.532` vs. `-2.267` for Cross BTC). On `1d` Multi L/S, `final` had slightly higher Sharpe (`+0.192` vs. `+0.139`) but worse log-return (`-0.274` vs. `-0.125`) due to higher turnover (`1,248` vs. `1,065` trades).
- **Phase 2 Softmax gating diagnostic (`1d` Multi L/S, `n = 15`):** On the held-out test set, $\theta = 0.45$ cut trades by 71% (`1,065 → 304`), lifting Sharpe to `+0.180` (`[+0.055, +0.308]`, $p = 0.017$) and turning mean log-return positive (`+0.010`), though `greedy` ranked highest on the bullish validation year (`+1.300` vs. `+1.103`).

</details>

---

## 5. Expanding-Window Walk-Forward CV (`2023` – `2026`)

Each annual fold trains on all prior history strictly before the 1-year validation window, selects checkpoints on validation only, and evaluates on the following unseen calendar year (`n = 8` seeds/fold, 6 assets, 12 bps/side):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/walkforward-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/walkforward-light.png" />
  <img alt="TDQN Expanding-Window Walk-Forward CV" src="./assets/walkforward-dark.png" width="100%" />
</picture>

<br />

| Test Year (BTC Return) | `1d` TDQN Sharpe (95% CI) | `1d` B&H | `1d` Mom(20 / 60) | `1d` Matched Rand | $p$ vs. 0 (Holm) | $p$ vs. Rand | `4h` TDQN Sharpe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2023** (`+154.5%`) | **`+0.278`** `[+0.00, +0.52]` | `+1.585` | `-0.017` / `+0.757` | `-0.514` | `0.099` (`0.197`) | `7.3e-4` | `-0.007` |
| **2024** (`+111.8%`) | **`+0.699`** `[+0.41, +0.96]` | `+1.179` | `+0.139` / `+0.111` | `-0.351` | `0.0021` (**`0.0084`**) | `1.2e-4` | `+0.014` |
| **2025** (`-7.3%`) | **`+0.258`** `[+0.04, +0.46]` | `-0.025` | `+0.362` / `+0.568` | `-0.413` | `0.061` (`0.184`) | `4.8e-4` | `-0.896` |
| **2026** (`-50.4%`) | `-0.120` `[-0.58, +0.37]` | `-1.764` | `+1.991` / `+1.665` | `-0.385` | `0.662` (`0.662`) | `0.356` | `-1.316` |
| **Pooled (32 seed-folds)** | **`+0.279 ± 0.561`** | `+0.244` | `+0.619` / `+0.775` | `-0.416` | **`0.0085`** *(raw)* | — | `-0.551 ± 0.775` |

---

## 6. Multi-Seed Hyperparameter & Component Ablation (`1d`)

All 20 unique configurations were evaluated with `n = 8` independent seeds (160 runs) on the primary `1d` split at 12 bps/side. Validation and held-out test Sharpe are plotted separately to expose regime-shift gaps (Spearman rank correlation between validation and test across the 20 configs: $\rho = +0.200$, $p = 0.398$):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/ablation-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/ablation-light.png" />
  <img alt="TDQN Multi-Seed Hyperparameter Ablation" src="./assets/ablation-dark.png" width="100%" />
</picture>

<br />

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/arch-ablation-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/arch-ablation-light.png" />
  <img alt="TDQN Architecture and RL Component Ablation" src="./assets/arch-ablation-dark.png" width="100%" />
</picture>

<br />

| Axis | Sweep Range | Test Peak (Sharpe, mean ± std) | Omnibus Test (Test Sharpe) | Empirical Finding |
| :--- | :--- | :---: | :---: | :--- |
| **Learning Rate ($\alpha$)** | `3e-5` – `3e-3` | `3e-4` (`+0.233 ± 0.49`) | ANOVA $F = 1.13$, $p = 0.360$ | Smooth inverted-U (underfits at `3e-5`, overshoots at `3e-3`), wide CIs |
| **Batch Size** | `64` – `512` | `128` (`+0.327 ± 0.37`, LR `+0.116`) | ANOVA $F = 0.14$, $p = 0.938$ | Flat plateau (`+0.22` to `+0.33`); sharp single-seed spikes vanish |
| **Softmax Threshold ($\theta$)** | `greedy`, `0.35` – `0.75` | `0.40` (`+0.334 ± 0.28`, LR `+0.209`) | — *(same 8 models)* | Both val (`+1.245`) & test peak at `0.40`; cuts trades 46% (`1,013 → 545`) |
| **Epsilon Decay** | `0.99998` – `0.9995` | `0.9999` (`+0.315 ± 0.37`, LR `+0.081`) | ANOVA $F = 3.54$, **`p = 0.016`** | Moderate decay beats premature collapse (`0.9998`, `0.9995`) & slow decay |

- **Architecture & reward:** `Plain DQN` (no Double/Dueling/LayerNorm) scored highest on validation (`+1.399`) but worst on test (`-0.007`, classic Q-overestimation). Adding **Double DQN + LayerNorm** lifted test Sharpe to **`+0.272 ± 0.37`** (LR `+0.043`, $p = 0.021$ vs. B&H); adding **Dueling** was statistically neutral (`+0.233 ± 0.49`). The $n$-step horizon peaked at **$n = 3$** (`+0.233` vs. `n=1: +0.057`, `n=5: +0.188`, `n=10: +0.075`). **Sparse rewards** triggered at least one 1× short liquidation in **5/8 seeds** (mean log-return **`-3.771`**), whereas the base dense mark-to-market reward had **0/23** liquidations across Phases 1–2.

---

## 7. Repository Structure

```text
rl-dqn-crypto-trading/
├── main.py                        # CLI entry point (prepare / train / evaluate)
├── requirements.txt               # PyTorch, TA-Lib, CCXT, SciPy, Matplotlib, pytest
├── assets/                        # Dark/light theme-adaptive evaluation & ablation plots
├── experiments/
│   ├── run_study.py               # Multi-seed primary, walk-forward, and ablation runner
│   └── generate_plots.py          # Reproducible figure generator from results/phase*.json
├── src/
│   ├── config.py                  # TDQNConfig defaults, symbols, MDP constants
│   ├── data_preprocessing.py      # Paginated CCXT fetch, stationary TA-Lib, causal z-score
│   ├── env.py                     # Vectorized multi-asset trading env (raw-close PnL)
│   ├── replay.py                  # Off-policy n-step circular buffer w/ tail flushing
│   ├── model.py                   # PyTorch Dueling/MLP QNetwork + masked Softmax
│   ├── agent.py                   # TDQNAgent (Double DQN, Huber loss, Polyak sync)
│   ├── trainer.py                 # Vectorized training loop & val-only checkpointing
│   ├── evaluator.py               # Exact 1× backtester, fast NumPy eval, baselines
│   └── stats.py                   # Bootstrap CI, t-test, Wilcoxon, Welch, Holm-Bonferroni
└── tests/
    └── test_tdqn.py               # 10 unit tests (zero look-ahead, PnL, flush, parity)
```

---

## 8. Quick Start

```bash
# 1. Create environment and install dependencies (example: CUDA 12.4)
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Run leakage & accounting unit tests (10 tests)
pytest tests/test_tdqn.py -v

# 3. Download full paginated Binance OHLCV history (1d & 4h)
python main.py prepare --timeframes 1d 4h --since 2017-08-01

# 4. Train a single daily seed and evaluate on strictly held-out test split
python main.py train --timeframe 1d --norm-window 180 --steps 160000 --device cuda --verbose
python main.py evaluate --timeframe 1d --norm-window 180 --policy softmax --threshold 0.40

# 5. Reproduce the full 298-run study & regenerate dark/light plots
python experiments/run_study.py --phases primary walkforward ablation --workers 4 --device cuda
python experiments/generate_plots.py
```

---

## 9. Limitations & Notes

- **Earlier revision caveat:** The original repository (TensorFlow/Keras, `12f27af`) computed log-returns on full-dataset `MinMaxScaler`-normalized prices (with `0.0` replaced by column mean), introducing look-ahead bias and inflated returns (`+4.46` log-return over 5 trades without fees). The numbers above supersede those results under a strictly causal, fee-adjusted evaluation.
- **Validation-to-test regime gap:** Selecting checkpoints on a single bullish validation year (`2023-07` – `2024-07`) yields weak rank correlation ($\rho = +0.200$) with the subsequent mixed/bear test window; multi-regime or purged CV selection and longer-horizon features (e.g., 60-day trend) are promising next steps.
