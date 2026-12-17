# Trading Deep Q-Network (`rl-dqn-crypto-trading`)

> [!IMPORTANT]
> ### Built Upon My Original 2022 Research Paper
> This project is a **full methodological and engineering rebuild** based on my **2022 IB Computer Science Extended Essay** (4,000 words):
>
> 📄 **[`Seungheon_Jeong_EE_Final.docx` — *The Implementation of DQN in Asset Trading* (2022)](./Seungheon_Jeong_EE_Final.docx)**  
> **Research Question:** *"To what extent does the optimization of the hyperparameters influence the profitability of the TDQN algorithm?"*
>
> In the 2022 paper (original code preserved at commit [`6a95e85`](https://github.com/Lucas-SJeong/rl-dqn-crypto-trading/tree/6a95e85)), limited compute forced single-seed sweeps and small samples — and a later code audit also revealed data leakage and reward-scaling bugs. This repository rebuilds the study in **PyTorch** with strictly causal features, realistic transaction friction, and **298 independent training runs** to test the original research question rigorously.

A PyTorch **off-policy $n$-step Double Dueling DQN** agent for cryptocurrency algorithmic trading with **strictly causal market features**, **inventory-conditioned action masking**, **masked Softmax confidence gating**, and **multi-seed / walk-forward statistical evaluation**.

<p align="center">
  <a href="#1-what-changed-2022-original-paper-vs-this-rebuild">What Changed</a> ·
  <a href="#2-key-findings--revisiting-the-2022-research-question">Key Findings</a> ·
  <a href="#3-primary-out-of-sample-results-2024-07--2026-12">OOS Results</a> ·
  <a href="#4-expanding-window-walk-forward-cv-2023--2026">Walk-Forward CV</a> ·
  <a href="#5-multi-seed-hyperparameter--component-ablation-1d">Ablation Study</a> ·
  <a href="#6-architecture-mdp--methodology">Architecture &amp; MDP</a> ·
  <a href="#7-repository-structure">Structure</a> ·
  <a href="#8-quick-start">Quick Start</a>
</p>

| Scale &amp; Coverage | 2022 Original EE | This Rebuild |
| :---: | :---: | :---: |
| **Historical Data** | 2 assets (`1d`, 1,000 bars each) | **6 assets** (`1d` + `4h`, **124,074 bars**, 2017-08 – 2026-12) |
| **Compute / Runs** | Single-seed sweeps, 50 eps/run | **298 independent runs** (**50.32M** env transitions, RTX 4060) |
| **Test Trades / Run** | ~3–8 closed trades | **~1,065** (`1d` multi) / **~3,168** (`4h` multi) |
| **Verification** | Single-run log-return only | **Bootstrap 95% CI, $t$ / Wilcoxon / Welch / Holm**, 10 unit tests |

---

## 1. What Changed: 2022 Original Paper vs. This Rebuild

In Section 8 (*Evaluation*) of the [2022 Extended Essay](./Seungheon_Jeong_EE_Final.docx), I noted:
> *"Due to the technical limitations (insufficient processing power), it was challenging to collect sufficient experimental data. An insufficient amount of experimental data has led to the overgeneralization of the analysis."*

Rebuilding from that baseline addresses **both** the compute limitation and four methodological bugs uncovered in the original codebase:

| Area | 2022 Original ([`6a95e85`](https://github.com/Lucas-SJeong/rl-dqn-crypto-trading/tree/6a95e85)) | This Rebuild | Why It Matters |
| :--- | :--- | :--- | :--- |
| **Price &amp; PnL Accounting** | Log-returns computed on `MinMaxScaler` `[0, 1]` prices; `0.0` replaced with column mean; **0 bps** fees | **Raw unscaled close prices**, exact 1× un-rebalanced long/short PnL, liquidation at $-100\%$ short loss, **12 bps/side** friction (plus `0` / `5` bps checks) | Eliminates artificial `ln(0.5 / 0.001) ≈ +6.21` return spikes and single-day zero-replacement jumps that inflated the 2022 `+4.46` result |
| **Feature Normalization** | `MinMaxScaler.fit_transform()` over the entire test series; raw non-stationary OHLC &amp; cumulative `AD` (12D state) | **Stationary, scale-invariant** versions of all 10 OHLC + TA-Lib features + 3 trend/vol features + 3 portfolio features (**16D state**); **strictly trailing causal rolling z-score** | Removes future look-ahead bias (verified to `1e-12` under future perturbations) and stabilizes cross-asset / cross-regime transfer |
| **Dataset &amp; Splitting** | `LRC/USDT` → `BTC/USDT` (`1d`, 1,000 bars); timestamps dropped so train &amp; test overlapped in calendar time | Paginated Binance OHLCV (`BTC`, `ETH`, `BNB`, `XRP`, `SOL`, plus delisted `LRC` through `2026-04-01`); **strictly disjoint chronological** Train / Val / Test + 4-year walk-forward CV | Prevents contemporaneous macro leakage, mitigates survivorship bias, and separates checkpoint selection (`val`) from final scoring (`test`) |
| **RL Algorithm &amp; Replay** | Plain MLP (`64×2`, MSE); stored **frozen on-policy scalar** $G$ in a 50-slot buffer; dropped final $n - 1$ tail transitions; episodic hard target sync | **Off-policy $n$-step Double Dueling DQN** (`128×2`, `LayerNorm`, `SiLU`, `SmoothL1Loss`, AdamW, Polyak $\tau = 0.005$); 100k–150k buffer storing raw tuples; **full tail flushing** | Eliminates Q-overestimation, stale on-policy targets (SARSA drift), catastrophic forgetting, and dropped terminal transitions |
| **Reward Signal** | Sparse realized log-return on close only | **Dense mark-to-market** incremental log-return (telescopes identically to sparse on every closed trade; sparse kept for ablation) | Prevents delayed credit assignment — sparse reward caused **5/8 seeds** to hold losing 1× shorts until liquidation |
| **Train/Test Step &amp; Policy** | Random interval per episode (`step ~ N(10, 5)`) in training vs. `step = 1` in eval; Softmax gate did not verify `BUY/SELL >= HOLD` | Consistent **`step = 1`** contiguous windows in both training and eval; **masked Softmax gate** triggers only when `BUY/SELL` is the top legal action and $\pi(a \mid s) \gt \theta$; terminal entries blocked | Removes train/eval dynamics mismatch and stops negative-EV entries when `HOLD` has the highest Q-value |
| **Backend &amp; Throughput** | TensorFlow/Keras `model.predict()` / `model.fit()` + pandas `iloc` inside the inner loop | **PyTorch (CUDA)** with vectorized NumPy env (`B = 32`), 4-worker parallel sweep runner, and zero-overhead NumPy sequential eval | Removes per-step Keras dispatch overhead; scales from 50 episodes/run to **160k–200k steps/run** across **298 runs** |
| **Statistical Rigor** | 1 seed per setting; no benchmark or confidence intervals | `n = 8–15` seeds (`n = 23` pooled base); `Buy & Hold`, `Momentum(20/60)`, **turnover-matched Random** (100–200 MC trials); bootstrap 95% CI, $t$ / Wilcoxon / Welch / Holm-Bonferroni | Separates genuine directional alpha from seed noise, bull-market drift, and transaction-cost drag |

---

## 2. Key Findings &amp; Revisiting the 2022 Research Question

> **Bottom line:** Under leak-free, fee-adjusted evaluation (`12 bps/side`, `2024-07` – `2026-12`), **daily (`1d`) TDQN learns statistically significant directional alpha** — beating turnover-matched random (`p = 3.6e-8`) and `Buy & Hold` (`p = 3.1e-4`), and transferring zero-shot from 5 altcoins to unseen future `BTC/USDT`. However, **turnover-driven fee drag keeps it below simple `Momentum(20/60)` rules at 12 bps**, and **4-hour (`4h`) fails even without fees**.

### Revisiting the 4 Hyperparameters from the 2022 Paper (`1d`, `n = 8` seeds/point)

| Hyperparameter | 2022 Single-Seed Conclusion | 2026 Multi-Seed Verdict (12 bps/side) |
| :--- | :--- | :--- |
| **Learning Rate ($\alpha$)** | Sharp inverted-U peaking at `0.0003` (`+4.46`) | **Partially confirmed:** gentle inverted-U still peaks at `3e-4` (`+0.233`), though wide CIs make the sweep non-significant overall (ANOVA $p = 0.360$) |
| **Replay Batch Size** | Inverted-U peaking sharply at `24` (`+4.86`) | **Refuted (was seed noise):** flat plateau across `64–512` (Sharpe `+0.22` to `+0.33`, ANOVA $p = 0.938$) |
| **Softmax Threshold ($\theta$)** | Monotonic trade drop (`8 → 3`), peak `0.333` (`+4.34`) | **Confirmed as a turnover filter:** in Phase 1, both `val` (`+1.245`) and `test` (`+0.334`, log-ret `+0.209`) peak at $\theta = 0.40$, cutting trades by **46%** (`1,013 → 545`) |
| **Epsilon Decay** | Noisy, no pattern; hypothesized as weaker | **Reversed:** once compute noise is removed, **only** $\varepsilon$-decay is omnibus-significant on held-out test Sharpe (ANOVA $p = 0.016$, Kruskal-Wallis $p = 0.022$) |

### Headline Empirical Takeaways

- **Daily (`1d`) directional alpha is real:** Across `n = 15` primary seeds (~1,065 trades/seed), `1d` Multi-Asset L/S achieves Sharpe **`+0.139 ± 0.211`** (`[+0.037, +0.244]`, $p = 0.023$ vs. 0) vs. `Buy & Hold` (`-0.120`) and turnover-matched `Random` (`-0.393`, ~1,067 trades, Welch $p = 3.6 \times 10^{-8}$). Pooling all **`n = 23`** independent base-config seeds (Phases 1 + 2) gives Sharpe **`+0.172 ± 0.328`** (`[+0.035, +0.297]`, $p = 0.020$, **69.6%** positive).
- **Zero-shot cross-asset transfer works on `1d`:** Trained strictly on 5 altcoins (`ETH`, `BNB`, `XRP`, `LRC`, `SOL`) before `2023-07` and tested on unseen future `BTC/USDT` (`n = 15`), TDQN scores Sharpe **`+0.578`** at 0 bps ($p = 4.3 \times 10^{-4}$), **`+0.365`** at 5 bps ($p = 0.0084$), and **`+0.066`** at 12 bps vs. matched `Random` **`-0.675`** ($p = 5.7 \times 10^{-6}$).
- **Costs dominate at retail spot rates:** At `0 bps` (`1d`), TDQN (`+0.470`) edges out `Momentum(20)` (`+0.435`). At `12 bps/side`, high turnover (~1,065 vs. 379 trades) drops mean log-return from `+0.301` to `-0.125`, behind `Momentum(20)` (`+0.319`) and `Momentum(60)` (`+0.847`, 210 trades).
- **4-hour (`4h`) fails even at `0 bps`:** Using the same short-horizon indicators, `4h` Multi-Asset L/S yields Sharpe **`-0.188`** at 0 bps ($p = 2.2 \times 10^{-4}$) and **`-1.125`** at 12 bps (~3,168 trades), matching turnover-matched `Random` (`-1.160`, $p = 0.745$).
- **Algorithmic design matters more than minor tuning:** Upgrading `Plain DQN` (`-0.007`) to `Double DQN + LayerNorm` (`+0.272`) and replacing sparse rewards (**5/8** seeds with $\ge 1$ short liquidation, mean log-ret `-3.771`) with dense MTM rewards (**0/23** liquidations) produced far larger gains than tuning batch size or learning rate.

---

## 3. Primary Out-of-Sample Results (`2024-07` – `2026-12`)

The held-out 2.5-year test window spans three distinct regimes: the **2024 H2 rally**, **2025 sideways chop**, and **2026 bear market** (`BTC -50.4%`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/primary-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/primary-light.png" />
  <img alt="TDQN Primary Held-Out OOS Evaluation" src="./assets/primary-dark.png" width="100%" />
</picture>

<br />

### Performance at `12 bps/side` (`best_val` checkpoint, greedy policy)

| Setup (`n`) | TDQN Sharpe (95% CI) | Log-Ret | MDD | Trades | B&amp;H | Mom(20 / 60) | Matched Rand | $p$ (vs. Rand) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1d` Multi L/S** (`15`) | **`+0.139`** `[+0.037, +0.244]` | `-0.125` | `63.1%` | `1,065` | `-0.120` | `+0.319` / `+0.847` | `-0.393` | **`3.6e-8`** |
| **`1d` Multi L/O** (`10`) | `+0.000` `[-0.144, +0.149]` | `-0.212` | `58.3%` | `752` | `-0.120` | `-0.016` / `+0.532` | `-0.368` | **`0.0011`** |
| **`1d` Cross `BTC`** (`15`) | `+0.066` `[-0.144, +0.275]` | `-0.137` | `59.7%` | `208` | `-0.075` | `+0.148` / `+0.915` | `-0.675` | **`5.7e-6`** |
| **`4h` Multi L/S** (`12`) | `-1.125` `[-1.312, -0.939]` | `-2.067` | `87.2%` | `3,168` | `-0.088` | `-0.624` / `+0.129` | `-1.160` | `0.745` |
| **`4h` Multi L/O** (`10`) | `-0.768` `[-0.982, -0.567]` | `-1.101` | `75.4%` | `2,115` | `-0.088` | `-0.683` / `-0.013` | `-0.866` | `0.402` |
| **`4h` Cross `BTC`** (`12`) | `-1.532` `[-1.965, -1.105]` | `-1.751` | `85.0%` | `521` | `-0.064` | `-0.856` / `-0.361` | `-1.473` | `0.808` |

### Transaction-Cost Sensitivity (Mean Sharpe, One-Way Cost)

| Setup | `0 bps` (Frictionless) | `5 bps` (Futures / VIP) | `12 bps` (Spot + Slip) | `Mom(20)` at `0 bps` |
| :--- | :---: | :---: | :---: | :---: |
| **`1d` Multi L/S** | **`+0.470`** (LR `+0.301`, $p = 4.1 \times 10^{-6}$) | **`+0.332`** (LR `+0.123`, $p = 7.4 \times 10^{-5}$) | **`+0.139`** (LR `-0.125`, $p = 0.023$) | `+0.435` |
| **`1d` Cross `BTC`** | **`+0.578`** (LR `+0.364`, $p = 4.3 \times 10^{-4}$) | **`+0.365`** (LR `+0.155`, $p = 0.0084$) | `+0.066` (LR `-0.137`, $p = 0.562$) | — |
| **`4h` Multi L/S** | `-0.188` (LR `-0.799`, $p = 2.2 \times 10^{-4}$) | `-0.578` (LR `-1.327`, $p = 7.5 \times 10^{-7}$) | `-1.125` (LR `-2.067`, $p = 2.7 \times 10^{-7}$) | `+0.079` |

<details>
<summary><b>Per-Asset Breakdown (1d Multi L/S, n = 15) &amp; Checkpoint / Gating Diagnostics</b></summary>

| Asset (Test Bars) | TDQN Sharpe (mean ± std) | TDQN Log-Ret | Trades | B&amp;H Sharpe | B&amp;H Log-Ret |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BTC/USDT` (899) | `-0.145 ± 0.37` | `-0.338` | `197` | `-0.075` | `-0.359` |
| `ETH/USDT` (899) | **`+0.246 ± 0.75`** | `-0.094` | `187` | `-0.211` | `-0.931` |
| `BNB/USDT` (899) | `-0.638 ± 0.40` | `-0.913` | `180` | `+0.024` | `-0.295` |
| `XRP/USDT` (899) | **`+0.814 ± 0.51`** | **`+0.803`** | `175` | `+0.610` | `+0.428` |
| `LRC/USDT` (640, delisted `2026-04-01`) | **`+0.303 ± 0.76`** | `-0.106` | `137` | `-0.921` | `-2.246` (`-89.4%`) |
| `SOL/USDT` (899) | **`+0.253 ± 0.31`** | `-0.106` | `190` | `-0.145` | `-0.998` |

- **`best_val` vs. `final` checkpoint:** On `4h`, validation early stopping consistently reduced overfitting (`-1.125` vs. `-1.346` Multi L/S; `-1.532` vs. `-2.267` Cross BTC). On `1d` Multi L/S, `final` had slightly higher Sharpe (`+0.192` vs. `+0.139`) but lower log-return (`-0.274` vs. `-0.125`) due to higher turnover (`1,248` vs. `1,065` trades).
- **Phase 2 Softmax gating diagnostic (`1d` Multi L/S, `n = 15`):** On held-out test, $\theta = 0.45$ cut trades by **71%** (`1,065 → 304`), lifting Sharpe to `+0.180` (`[+0.055, +0.308]`, $p = 0.017$) and turning mean log-return positive (`+0.010`), though `greedy` ranked highest on the bullish validation year (`+1.300` vs. `+1.103`).

</details>

---

## 4. Expanding-Window Walk-Forward CV (`2023` – `2026`)

Each annual fold trains on all prior history before a 1-year validation window, selects checkpoints on validation only, and tests on the following unseen calendar year (`n = 8` seeds/fold, 6 assets, `12 bps/side`):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/walkforward-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/walkforward-light.png" />
  <img alt="TDQN Expanding-Window Walk-Forward CV" src="./assets/walkforward-dark.png" width="100%" />
</picture>

<br />

| Test Year (BTC Return) | `1d` TDQN Sharpe (95% CI) | `1d` B&amp;H | `1d` Mom(20 / 60) | `1d` Matched Rand | $p$ vs. 0 (Holm) | $p$ vs. Rand | `4h` TDQN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2023** (`+154.5%`) | **`+0.278`** `[+0.00, +0.52]` | `+1.585` | `-0.017` / `+0.757` | `-0.514` | `0.099` (`0.197`) | **`7.3e-4`** | `-0.007` |
| **2024** (`+111.8%`) | **`+0.699`** `[+0.41, +0.96]` | `+1.179` | `+0.139` / `+0.111` | `-0.351` | `0.0021` (**`0.0084`**) | **`1.2e-4`** | `+0.014` |
| **2025** (`-7.3%`) | **`+0.258`** `[+0.04, +0.46]` | `-0.025` | `+0.362` / `+0.568` | `-0.413` | `0.061` (`0.184`) | **`4.8e-4`** | `-0.896` |
| **2026** (`-50.4%`) | `-0.120` `[-0.58, +0.37]` | `-1.764` | `+1.991` / `+1.665` | `-0.385` | `0.662` (`0.662`) | `0.356` | `-1.316` |
| **Pooled (`32` runs)** | **`+0.279 ± 0.561`** | `+0.244` | `+0.619` / `+0.775` | `-0.416` | **`0.0085`** *(raw)* | — | `-0.551 ± 0.775` |

- On `1d`, TDQN beats turnover-matched random in **all 4 years** ($p \lt 0.001$ in 2023–2025), outperforms `Momentum(20/60)` in 2024 (`+0.699`), and cushions the 2026 drawdown (`-0.120` vs. B&amp;H `-1.764`). `Momentum(20/60)` leads overall mainly by riding the sustained 2026 downtrend short (`+1.991` / `+1.665`).
- On `4h`, TDQN actually beats matched random in 2023 (`-0.007` vs. `-1.514`, $p = 1.2 \times 10^{-5}$) and 2024 (`+0.014` vs. `-1.144`, $p = 1.5 \times 10^{-4}$), showing weak gross edge erased by ~1,500–1,650 trades/year, before collapsing in 2025–2026.

---

## 5. Multi-Seed Hyperparameter &amp; Component Ablation (`1d`)

All 20 unique configurations were trained for `n = 8` independent seeds (**160 runs**) on the primary `1d` split at `12 bps/side`. Validation and held-out test curves are shown separately to expose regime-shift gaps (Spearman rank correlation across the 20 configs: $\rho = +0.200$, $p = 0.398$).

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

<details>
<summary><b>Architecture &amp; RL Component Summary Table (1d, n = 8, 12 bps/side)</b></summary>

| Variant | Val Sharpe | Test Sharpe (mean ± std) | Test Log-Ret | MDD | $p$ vs. B&amp;H | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Plain DQN` (no Dbl/Duel/LN) | `+1.399` | `-0.007 ± 0.25` | `-0.430` | `68.5%` | `0.244` | Highest val, worst test (overestimation) |
| `Double DQN + LayerNorm` | `+1.335` | **`+0.272 ± 0.37`** | **`+0.043`** | **`61.2%`** | **`0.021`** | Main driver of test improvement |
| `Double Dueling` (Base, $n=3$) | `+1.181` | `+0.233 ± 0.49` | `-0.007` | `62.6%` | `0.083` | Neutral vs. `Double DQN` within CI |
| `n-step = 1` / `5` / `10` | `+1.19` / `+1.36` / `+1.27` | `+0.057` / `+0.188` / `+0.075` | `-0.235` / `-0.066` / `-0.237` | `62.7–64.2%` | `0.086` / `0.018` / `0.047` | Bias-variance peak at $n = 3$ |
| `Sparse Reward` | `+1.336` | `+0.203 ± 0.23` | **`-3.771`** | `71.5%` | `0.005` | **5/8 seeds** had $\ge 1$ short liquidation |
| `Dropout = 0.1` | `+1.341` | `+0.154 ± 0.39` | `-0.123` | `64.7%` | `0.088` | Slightly lower turnover (`894` vs. `1,013`) |

</details>

---

## 6. Architecture, MDP &amp; Methodology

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

### Exact Reward &amp; Double DQN Target

Defining 1× un-rebalanced mark-to-market equity multiple $m(P) = \max(10^{-4}, 1 + q_t (P / P_{\text{entry}} - 1))$ for position $q_t \in \lbrace -1, +1 \rbrace$ and one-way friction $c = \text{fee} + \text{slippage}$ (default $c = 0.0012$):

```math
r_t^{\text{dense}} = \mathbf{1}_{[q_t \neq 0]} \ln\!\left(\frac{m(P_{t+1})}{m(P_t)}\right) + \mathbf{1}_{[\text{trade}_t]} \ln(1 - c)
```

```math
y_t = R_{t:t+k} + (1 - d_{t+k}) \, \gamma^k \, Q\!\left(s_{t+k},\; \arg\max_{a \in \mathcal{A}(s_{t+k})} Q(s_{t+k}, a; \theta);\; \theta^-\right)
```

- **Causal dataset &amp; splits:** Binance spot via CCXT (`BTC`, `ETH`, `BNB`, `XRP`, `SOL`, `LRC` up to `2026-04-01`; open final bar dropped). Primary split: Train `< 2023-07-01` (`1d`: 9,185 / `4h`: 60,056), Val `2023-07-01` – `2024-06-30` (2,196 / 13,176), Test `2024-07-01` – `2026-12-16/17` (5,135 / 30,810).
- **Action masking &amp; execution:** Discrete $\lbrace \text{BUY}, \text{SELL}, \text{HOLD} \rbrace$ masked by inventory (no pyramiding; single-step exit to flat; force-close on terminal bar). Evaluation runs masked greedy $\arg\max$ or masked Softmax gating $\pi(a \mid s) \gt \theta$.
- **Statistical testing:** Annualized Sharpe ($\sqrt{365}$ for `1d`, $\sqrt{2190}$ for `4h`), 10,000-resample bootstrap 95% CI, two-sided one-sample $t$-test, Wilcoxon signed-rank, Welch two-sample $t$-test vs. turnover-matched random, and Holm-Bonferroni correction.

<details>
<summary><b>16D State Space Specification (Strictly Trailing Rolling Z-Score, clipped to [-5, 5])</b></summary>

Window $W = 180$ bars (`1d`) or $W = 360$ bars (`4h`); row $t$ depends strictly on bars $\le t$.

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
| `15` | `unrealized_pnl` | $\tanh(\text{gross return} / 0.10)$ while open, else `0.0` |

</details>

---

## 7. Repository Structure

```text
rl-dqn-crypto-trading/
├── Seungheon_Jeong_EE_Final.docx  # Original 2022 IB Computer Science Extended Essay (4,000 words)
├── main.py                        # CLI entry point (prepare / train / evaluate)
├── requirements.txt               # PyTorch, TA-Lib, CCXT, SciPy, Matplotlib, pytest
├── assets/                        # Dark/light theme-adaptive evaluation & ablation plots (8 PNGs)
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

# 4. Train a single daily seed and evaluate on the strictly held-out test split
python main.py train --timeframe 1d --norm-window 180 --steps 160000 --device cuda --verbose
python main.py evaluate --timeframe 1d --norm-window 180 --policy softmax --threshold 0.40

# 5. Reproduce the full 298-run study & regenerate dark/light plots
python experiments/run_study.py --phases primary walkforward ablation --workers 4 --device cuda
python experiments/generate_plots.py
```

---

## 9. Limitations &amp; Next Steps

- **Validation-to-test regime gap:** Selecting checkpoints on a single bullish validation year (`2023-07` – `2024-07`) yields weak rank correlation ($\rho = +0.200$, $p = 0.398$) with the subsequent mixed/bear test window. Multi-regime or purged CV selection and ensemble averaging across seeds are natural next steps.
- **Horizon &amp; turnover:** Because `Momentum(60)` (`210` trades, Sharpe `+0.847`) strongly beat TDQN (`1,065` trades, Sharpe `+0.139`) at `12 bps/side`, adding longer-horizon regime features (e.g., 60/120-day trend) or explicit turnover regularization is likely to matter more than further MLP tuning.
