"""Unit tests verifying zero look-ahead leakage, exact PnL/friction accounting,
n-step terminal flushing, legal action masking, and PyTorch TDQN training invariants.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.agent import TDQNAgent, select_eval_action_from_q
from src.config import BUY, HOLD, LONG_INVENTORY, NO_INVENTORY, SELL, SHORT_INVENTORY, TDQNConfig
from src.data_preprocessing import (
    AssetArray,
    FEATURE_COLUMNS,
    build_causal_asset_frame,
    split_assets_chronologically,
)
from src.env import VectorTradingEnv, legal_action_masks
from src.evaluator import (
    eval_buy_and_hold,
    evaluate_agent_on_asset,
    run_policy_backtest,
)
from src.replay import NStepAccumulator, NStepReplayBuffer
from src.stats import holm_bonferroni, one_sample_tests
from src.trainer import train_tdqn


def _make_synthetic_ohlcv(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.02, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0.0, 0.005, size=n))
    spread = np.abs(rng.normal(0.0, 0.015, size=n))
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    vol = rng.uniform(100.0, 5000.0, size=n)
    start_ms = int(pd.Timestamp("2020-01-01", tz="UTC").timestamp() * 1000)
    ts = start_ms + np.arange(n, dtype=np.int64) * 86_400_000
    return pd.DataFrame(
        {"timestamp": ts, "open": open_, "high": high, "low": low, "close": close, "volume": vol}
    )


def _make_asset(prices, seed: int = 0, symbol: str = "TEST/USDT", start: str = "2022-01-01") -> AssetArray:
    p = np.asarray(prices, dtype=np.float64)
    n = len(p)
    rng = np.random.default_rng(seed)
    feats = rng.normal(0.0, 1.0, size=(n, len(FEATURE_COLUMNS))).astype(np.float32)
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    ts = start_ms + np.arange(n, dtype=np.int64) * 86_400_000
    return AssetArray(symbol=symbol, timestamps=ts, features=feats, close=p)


def test_causal_features_zero_lookahead():
    """Perturbing future OHLCV rows (t > cutoff) must NOT alter features at t <= cutoff."""
    df = _make_synthetic_ohlcv(450, seed=1)
    cutoff = 350

    df_perturbed = df.copy()
    df_perturbed.loc[cutoff + 1 :, ["open", "high", "low", "close"]] *= 10.0
    df_perturbed.loc[cutoff + 1 :, "volume"] *= 50.0

    f_orig = build_causal_asset_frame(df, norm_window=60)
    f_pert = build_causal_asset_frame(df_perturbed, norm_window=60)
    cutoff_ts = int(df["timestamp"].iloc[cutoff])

    sub_orig = f_orig[f_orig["timestamp"] <= cutoff_ts].reset_index(drop=True)
    sub_pert = f_pert[f_pert["timestamp"] <= cutoff_ts].reset_index(drop=True)
    assert len(sub_orig) > 100
    np.testing.assert_allclose(
        sub_orig[FEATURE_COLUMNS].to_numpy(),
        sub_pert[FEATURE_COLUMNS].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_array_equal(sub_orig["raw_close"].to_numpy(), sub_pert["raw_close"].to_numpy())


def test_raw_close_scale_invariance():
    """Multiplying all OHLC prices by 1000x must leave stationary causal features identical."""
    df1 = _make_synthetic_ohlcv(400, seed=2)
    df2 = df1.copy()
    df2[["open", "high", "low", "close"]] *= 1000.0
    f1 = build_causal_asset_frame(df1, norm_window=60)
    f2 = build_causal_asset_frame(df2, norm_window=60)
    np.testing.assert_allclose(
        f1[FEATURE_COLUMNS].to_numpy(),
        f2[FEATURE_COLUMNS].to_numpy(),
        rtol=1e-4,
        atol=1e-4,
    )


def test_chronological_split_strictly_disjoint():
    a = _make_asset(np.linspace(10.0, 20.0, 1000), start="2020-01-01")
    tr, va, te = split_assets_chronologically(
        {"BTC/USDT": a}, train_end="2021-07-01", val_end="2022-01-01"
    )
    assert len(tr) == 1 and len(va) == 1 and len(te) == 1
    assert tr[0].timestamps.max() < va[0].timestamps.min()
    assert va[0].timestamps.max() < te[0].timestamps.min()


def test_dense_and_sparse_rewards_telescope_identically():
    """Dense MTM and sparse realized rewards must sum to identical exact log-return (long & short)."""
    prices = [100.0, 110.0, 105.0, 125.0, 120.0, 90.0, 95.0, 80.0, 85.0, 100.0]
    asset = _make_asset(prices)
    # Schedule: enter long t=0 (100), exit t=3 (125), enter short t=4 (120), exit t=7 (80)
    sched = [BUY, HOLD, HOLD, SELL, SELL, HOLD, HOLD, BUY, HOLD]
    cost = 0.002

    totals = {}
    for mode in ("dense", "sparse"):
        env = VectorTradingEnv(
            [asset], num_envs=1, episode_len=len(prices) - 1,
            cost_rate=cost, reward_mode=mode, seed=0,
        )
        env.reset()
        total_r = 0.0
        for act in sched:
            _, _, r, done, _ = env.step(np.array([act]))
            total_r += float(r[0])
        assert done[0]
        totals[mode] = total_r

    expected_long = math.log(125.0 / 100.0) + 2.0 * math.log(1.0 - cost)
    expected_short = math.log(2.0 - 80.0 / 120.0) + 2.0 * math.log(1.0 - cost)
    expected = expected_long + expected_short

    assert totals["dense"] == pytest.approx(expected, abs=1e-6)
    assert totals["sparse"] == pytest.approx(expected, abs=1e-6)

    # Evaluator must match the exact same number
    m = run_policy_backtest(
        asset,
        lambda t, pos, hb, un, mask: sched[t] if t < len(sched) else HOLD,
        cost_rate=cost,
    )
    assert m.cumulative_log_return == pytest.approx(expected, abs=1e-10)
    assert m.trade_count == 2


def test_terminal_cannot_open_and_buy_and_hold_exact():
    prices = [100.0, 150.0, 200.0]
    asset = _make_asset(prices)
    cost = 0.001
    bh = eval_buy_and_hold(asset, cost_rate=cost)
    expected = math.log(2.0 * (1.0 - cost) ** 2)
    assert bh.cumulative_log_return == pytest.approx(expected, abs=1e-12)
    assert bh.trade_count == 1

    # Always HOLD -> 0 trades, 0 return
    flat = run_policy_backtest(asset, lambda *args: HOLD, cost_rate=cost)
    assert flat.trade_count == 0
    assert flat.cumulative_log_return == pytest.approx(0.0, abs=1e-12)


def test_nstep_accumulator_flushes_all_tail_transitions():
    """An episode of length T must emit all T transitions (no dropped tail n-1 steps)."""
    buf = NStepReplayBuffer(capacity=100, n_state=4, n_actions=3, seed=0)
    acc = NStepAccumulator(num_envs=1, n_step=3, gamma=0.9)
    mask = np.array([[True, True, True]], dtype=bool)
    rewards_seq = [1.0, 2.0, 3.0, 4.0, 5.0]
    for t, r in enumerate(rewards_seq):
        s = np.full((1, 4), float(t), dtype=np.float32)
        ns = np.full((1, 4), float(t + 1), dtype=np.float32)
        done = np.array([t == len(rewards_seq) - 1], dtype=bool)
        acc.add_batch(s, np.array([0]), np.array([r], dtype=np.float32), ns, done, mask, buf)

    assert len(buf) == 5
    # t=0: 1 + 0.9*2 + 0.81*3, not done, gamma=0.729
    assert buf.rewards[0] == pytest.approx(1.0 + 1.8 + 2.43, abs=1e-5)
    assert buf.dones[0] == 0.0 and buf.gammas[0] == pytest.approx(0.9 ** 3, abs=1e-5)
    # t=3 (tail): 4 + 0.9*5, done=1, gamma=0
    assert buf.rewards[3] == pytest.approx(4.0 + 4.5, abs=1e-5)
    assert buf.dones[3] == 1.0 and buf.gammas[3] == 0.0
    # t=4 (last): 5, done=1, gamma=0
    assert buf.rewards[4] == pytest.approx(5.0, abs=1e-5)
    assert buf.dones[4] == 1.0 and buf.gammas[4] == 0.0


def test_legal_action_masks_and_softmax_gate():
    inv = np.array([NO_INVENTORY, LONG_INVENTORY, SHORT_INVENTORY])
    m = legal_action_masks(inv, allow_short=True)
    assert m[0].tolist() == [True, True, True]
    assert m[1].tolist() == [False, True, True]
    assert m[2].tolist() == [True, False, True]

    m_lo = legal_action_masks(inv, allow_short=False)
    assert m_lo[0].tolist() == [True, False, True]

    # When HOLD has highest Q, softmax gate must NOT enter BUY even if pi[BUY] > threshold
    q = np.array([1.0, 0.0, 1.2])
    assert select_eval_action_from_q(q, m[0], policy="softmax", threshold=0.333) == HOLD
    # When BUY is highest and exceeds threshold -> BUY
    q2 = np.array([2.0, 0.0, 0.0])
    assert select_eval_action_from_q(q2, m[0], policy="softmax", threshold=0.50) == BUY
    # When BUY is highest but below threshold -> HOLD
    assert select_eval_action_from_q(q2, m[0], policy="softmax", threshold=0.90) == HOLD


def test_train_and_checkpoint_roundtrip_smoke(tmp_path: Path):
    asset = _make_asset(100.0 * np.exp(np.cumsum(np.random.default_rng(7).normal(0, 0.02, 200))))
    ckpt = tmp_path / "tdqn.pt"
    cfg = TDQNConfig(
        total_env_steps=512,
        eval_every=256,
        start_replay=64,
        batch_size=32,
        num_envs=4,
        episode_len=64,
        hidden_units=32,
        min_val_trades=0,
        device="cpu",
        seed=123,
    )
    res = train_tdqn([asset], [asset], cfg, save_best_path=str(ckpt))
    assert ckpt.exists()
    m1 = evaluate_agent_on_asset(res.agent, asset)

    agent2 = TDQNAgent(cfg)
    assert agent2.load_weights(str(ckpt))
    m2 = evaluate_agent_on_asset(agent2, asset)
    assert m1.cumulative_log_return == pytest.approx(m2.cumulative_log_return, abs=1e-12)
    assert m1.trade_count == m2.trade_count


def test_stats_helpers():
    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    assert adj[0] == pytest.approx(0.04)
    assert adj[2] == pytest.approx(0.09)
    assert adj[1] == pytest.approx(0.09)  # monotonicity enforced
    assert adj[3] == pytest.approx(0.20)

    t = one_sample_tests([1.0, 1.2, 0.9, 1.1, 1.3, 0.8], null_mean=0.0)
    assert t["t_p_two_sided"] < 0.001
    assert t["pct_beats_null"] == 100.0


def test_fast_numpy_qnet_matches_pytorch():
    import torch
    from src.evaluator import _FastNumpyQNet
    from src.model import QNetwork

    rng = np.random.default_rng(99)
    for dueling in (True, False):
        for ln in (True, False):
            net = QNetwork(n_state=16, n_actions=3, hidden_units=64, dueling=dueling, layer_norm=ln, dropout=0.2)
            net.eval()
            fast = _FastNumpyQNet(net)
            xs = rng.normal(0.0, 2.0, size=(20, 16)).astype(np.float32)
            with torch.no_grad():
                pt_out = net(torch.from_numpy(xs)).numpy()
            np_out = np.stack([fast(x) for x in xs], axis=0)
            np.testing.assert_allclose(np_out, pt_out, rtol=1e-4, atol=1e-5)

