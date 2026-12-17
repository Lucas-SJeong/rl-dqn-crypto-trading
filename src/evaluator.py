"""Exact un-rebalanced 1x backtest evaluator and benchmark baselines."""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .agent import TDQNAgent, select_eval_action_from_q
from .config import (
    BARS_PER_YEAR,
    BUY,
    HOLD,
    LONG_INVENTORY,
    NO_INVENTORY,
    SELL,
    SHORT_INVENTORY,
    TDQNConfig,
)
from .data_preprocessing import AssetArray, format_date_range
from .env import legal_action_mask_scalar


@dataclass
class BacktestMetrics:
    symbol: str
    timeframe: str
    start_date: str
    end_date: str
    n_bars: int
    cumulative_log_return: float
    total_return_pct: float
    cagr_pct: float
    sharpe: float
    sortino: float
    max_drawdown_pct: float
    calmar: float
    trade_count: int
    win_rate_pct: float
    profit_factor: float
    avg_hold_bars: float
    exposure_pct: float
    long_pct: float
    short_pct: float
    equity_curve: np.ndarray
    timestamps: np.ndarray
    buy_indices: List[int]
    sell_indices: List[int]

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "n_bars": self.n_bars,
            "cumulative_log_return": self.cumulative_log_return,
            "total_return_pct": self.total_return_pct,
            "cagr_pct": self.cagr_pct,
            "sharpe": self.sharpe,
            "sortino": self.sortino,
            "max_drawdown_pct": self.max_drawdown_pct,
            "calmar": self.calmar,
            "trade_count": self.trade_count,
            "win_rate_pct": self.win_rate_pct,
            "profit_factor": self.profit_factor,
            "avg_hold_bars": self.avg_hold_bars,
            "exposure_pct": self.exposure_pct,
            "long_pct": self.long_pct,
            "short_pct": self.short_pct,
        }


def compute_equity_metrics(
    asset: AssetArray,
    equity_curve: np.ndarray,
    trade_log_returns: List[float],
    hold_bars_list: List[int],
    positions: np.ndarray,
    buy_indices: List[int],
    sell_indices: List[int],
    timeframe: str = "1d",
) -> BacktestMetrics:
    n_bars = len(asset)
    bpy = float(BARS_PER_YEAR.get(timeframe, 365))
    final_eq = max(float(equity_curve[-1]), 1e-8)
    cum_log_ret = math.log(final_eq)
    total_ret_pct = (final_eq - 1.0) * 100.0
    years = max((n_bars - 1) / bpy, 1.0 / bpy)
    cagr = (final_eq ** (1.0 / years) - 1.0) if final_eq > 1e-8 else -1.0
    cagr_pct = cagr * 100.0

    # Bar-level simple returns from mark-to-market equity
    if len(equity_curve) >= 2:
        prev_eq = np.maximum(equity_curve[:-1], 1e-8)
        bar_rets = np.diff(equity_curve) / prev_eq
        mean_r = float(np.mean(bar_rets))
        std_r = float(np.std(bar_rets, ddof=1)) if len(bar_rets) > 1 else 0.0
        sharpe = (mean_r / std_r * math.sqrt(bpy)) if std_r > 1e-12 else 0.0
        downside = np.minimum(bar_rets, 0.0)
        down_rms = float(np.sqrt(np.mean(downside ** 2)))
        sortino = (mean_r / down_rms * math.sqrt(bpy)) if down_rms > 1e-12 else 0.0
    else:
        sharpe = 0.0
        sortino = 0.0

    running_peak = np.maximum.accumulate(equity_curve)
    drawdowns = (running_peak - equity_curve) / np.maximum(running_peak, 1e-8)
    mdd_pct = float(np.max(drawdowns) * 100.0) if len(drawdowns) > 0 else 0.0
    calmar = (cagr_pct / mdd_pct) if mdd_pct > 1e-8 else 0.0

    trade_count = len(trade_log_returns)
    if trade_count > 0:
        tr = np.asarray(trade_log_returns, dtype=np.float64)
        win_rate = float(np.mean(tr > 0.0) * 100.0)
        gains = float(np.sum(np.expm1(tr[tr > 0.0])))
        losses = float(-np.sum(np.expm1(tr[tr < 0.0])))
        profit_factor = (gains / losses) if losses > 1e-12 else (float("inf") if gains > 0 else 0.0)
        # Cap inf profit factor for JSON safety/averaging
        profit_factor = min(profit_factor, 100.0)
        avg_hold = float(np.mean(hold_bars_list))
    else:
        win_rate = 0.0
        profit_factor = 0.0
        avg_hold = 0.0

    # Exposure over decision intervals 0..T-2
    pos_slice = positions[:-1] if len(positions) > 1 else positions
    long_pct = float(np.mean(pos_slice == LONG_INVENTORY) * 100.0)
    short_pct = float(np.mean(pos_slice == SHORT_INVENTORY) * 100.0)
    exposure_pct = long_pct + short_pct

    s_date, e_date = format_date_range(asset)
    return BacktestMetrics(
        symbol=asset.symbol,
        timeframe=timeframe,
        start_date=s_date,
        end_date=e_date,
        n_bars=n_bars,
        cumulative_log_return=cum_log_ret,
        total_return_pct=total_ret_pct,
        cagr_pct=cagr_pct,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown_pct=mdd_pct,
        calmar=calmar,
        trade_count=trade_count,
        win_rate_pct=win_rate,
        profit_factor=profit_factor,
        avg_hold_bars=avg_hold,
        exposure_pct=exposure_pct,
        long_pct=long_pct,
        short_pct=short_pct,
        equity_curve=equity_curve,
        timestamps=asset.timestamps,
        buy_indices=buy_indices,
        sell_indices=sell_indices,
    )


def run_policy_backtest(
    asset: AssetArray,
    action_fn,
    cost_rate: float = 0.0012,
    allow_short: bool = True,
    timeframe: str = "1d",
) -> BacktestMetrics:
    """Simulate exact 1x un-rebalanced isolated-margin trading on raw unscaled close prices.

    `action_fn(t, inventory, hold_bars, unrealized_gross_ret, legal_mask) -> int`
    """
    n = len(asset)
    close = asset.close
    equity = np.ones(n, dtype=np.float64)
    positions = np.zeros(n, dtype=np.float64)
    trade_log_rets: List[float] = []
    hold_bars_list: List[int] = []
    buy_indices: List[int] = []
    sell_indices: List[int] = []

    cash_eq = 1.0
    entry_eq = 1.0
    entry_price = 1.0
    pos = NO_INVENTORY
    hold_bars = 0
    fee_mult = max(1.0 - float(cost_rate), 1e-8)

    for t in range(n):
        p = max(float(close[t]), 1e-8)
        terminal = (t == n - 1)

        # Liquidate 1x short if price >= 2 * entry_price
        if pos == SHORT_INVENTORY and p >= 2.0 * entry_price:
            gross = 1e-8
            cash_eq = max(1e-8, entry_eq * gross * fee_mult)
            trade_log_rets.append(math.log(gross * fee_mult * fee_mult))
            hold_bars_list.append(hold_bars)
            pos = NO_INVENTORY
            hold_bars = 0
            buy_indices.append(t)

        unreal = pos * (p / entry_price - 1.0) if pos != NO_INVENTORY else 0.0
        mask = legal_action_mask_scalar(pos, allow_short)
        act = HOLD if terminal else int(action_fn(t, pos, hold_bars, unreal, mask))
        if not mask[act]:
            act = HOLD

        if pos == LONG_INVENTORY:
            if terminal or act == SELL:
                gross = max(1e-8, p / entry_price)
                cash_eq = max(1e-8, entry_eq * gross * fee_mult)
                trade_log_rets.append(math.log(gross) + 2.0 * math.log(fee_mult))
                hold_bars_list.append(hold_bars)
                pos = NO_INVENTORY
                hold_bars = 0
                sell_indices.append(t)
            else:
                hold_bars += 1
        elif pos == SHORT_INVENTORY:
            if terminal or act == BUY:
                gross = max(1e-8, 2.0 - p / entry_price)
                cash_eq = max(1e-8, entry_eq * gross * fee_mult)
                trade_log_rets.append(math.log(gross) + 2.0 * math.log(fee_mult))
                hold_bars_list.append(hold_bars)
                pos = NO_INVENTORY
                hold_bars = 0
                buy_indices.append(t)
            else:
                hold_bars += 1
        else:  # flat
            if not terminal and act == BUY:
                cash_eq = max(1e-8, cash_eq * fee_mult)
                entry_eq = cash_eq
                entry_price = p
                pos = LONG_INVENTORY
                hold_bars = 1
                buy_indices.append(t)
            elif not terminal and act == SELL and allow_short:
                cash_eq = max(1e-8, cash_eq * fee_mult)
                entry_eq = cash_eq
                entry_price = p
                pos = SHORT_INVENTORY
                hold_bars = 1
                sell_indices.append(t)

        positions[t] = pos
        if pos == NO_INVENTORY:
            equity[t] = cash_eq
        else:
            gross_now = max(1e-8, 1.0 + pos * (p / entry_price - 1.0))
            equity[t] = max(1e-8, entry_eq * gross_now)

    return compute_equity_metrics(
        asset=asset,
        equity_curve=equity,
        trade_log_returns=trade_log_rets,
        hold_bars_list=hold_bars_list,
        positions=positions,
        buy_indices=buy_indices,
        sell_indices=sell_indices,
        timeframe=timeframe,
    )


class _FastNumpyQNet:
    """Zero-overhead NumPy copy of QNetwork for sequential single-row backtest eval."""

    def __init__(self, net: torch.nn.Module) -> None:
        self.ops = []
        for m in net.backbone:
            if isinstance(m, torch.nn.Linear):
                self.ops.append(
                    ("linear", m.weight.detach().cpu().numpy().T.copy(), m.bias.detach().cpu().numpy().copy())
                )
            elif isinstance(m, torch.nn.LayerNorm):
                w = m.weight.detach().cpu().numpy().copy() if m.weight is not None else None
                b = m.bias.detach().cpu().numpy().copy() if m.bias is not None else None
                self.ops.append(("ln", w, b, float(m.eps)))
            elif isinstance(m, torch.nn.SiLU):
                self.ops.append(("silu",))
            elif isinstance(m, torch.nn.Dropout):
                pass
            else:
                raise TypeError(f"Unsupported layer in fast eval: {type(m)}")

        self.dueling = bool(net.dueling)
        if self.dueling:
            self.vw = net.value_head.weight.detach().cpu().numpy().T.copy()
            self.vb = net.value_head.bias.detach().cpu().numpy().copy()
            self.aw = net.adv_head.weight.detach().cpu().numpy().T.copy()
            self.ab = net.adv_head.bias.detach().cpu().numpy().copy()
        else:
            self.qw = net.q_head.weight.detach().cpu().numpy().T.copy()
            self.qb = net.q_head.bias.detach().cpu().numpy().copy()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        h = x
        for op in self.ops:
            kind = op[0]
            if kind == "linear":
                h = h @ op[1] + op[2]
            elif kind == "ln":
                mu = h.mean()
                var = ((h - mu) ** 2).mean()
                h = (h - mu) / math.sqrt(float(var) + op[3])
                if op[1] is not None:
                    h = h * op[1] + op[2]
            elif kind == "silu":
                h = h / (1.0 + np.exp(-np.clip(h, -40.0, 40.0)))
        if not self.dueling:
            return h @ self.qw + self.qb
        v = h @ self.vw + self.vb
        a = h @ self.aw + self.ab
        return v + (a - a.mean())


def evaluate_agent_on_asset(
    agent: TDQNAgent,
    asset: AssetArray,
    cost_rate: Optional[float] = None,
    policy: Optional[str] = None,
    threshold: Optional[float] = None,
    temperature: Optional[float] = None,
    timeframe: Optional[str] = None,
) -> BacktestMetrics:
    """Fast sequential evaluation of a trained TDQNAgent on one AssetArray."""
    cfg = agent.config
    eff_cost = cfg.cost_rate if cost_rate is None else float(cost_rate)
    eff_policy = cfg.eval_policy if policy is None else policy
    eff_thresh = cfg.trade_threshold if threshold is None else float(threshold)
    eff_temp = cfg.softmax_temperature if temperature is None else float(temperature)
    eff_tf = cfg.timeframe if timeframe is None else timeframe

    fast_net = _FastNumpyQNet(agent.online_net)
    feats = asset.features
    n_market = feats.shape[1]
    buf = np.empty(n_market + 3, dtype=np.float32)
    h_scale = cfg.hold_time_scale
    p_scale = cfg.pnl_scale

    def action_fn(t: int, pos: float, hold_bars: int, unreal: float, mask: np.ndarray) -> int:
        buf[:n_market] = feats[t]
        buf[n_market] = pos
        buf[n_market + 1] = math.tanh(hold_bars / h_scale)
        buf[n_market + 2] = math.tanh(unreal / p_scale) if pos != NO_INVENTORY else 0.0
        q = fast_net(buf)
        return select_eval_action_from_q(
            q, mask, policy=eff_policy, threshold=eff_thresh, temperature=eff_temp
        )

    return run_policy_backtest(
        asset, action_fn, cost_rate=eff_cost, allow_short=cfg.allow_short, timeframe=eff_tf
    )


def evaluate_agent_multi_asset(
    agent: TDQNAgent,
    assets: Sequence[AssetArray],
    **kwargs,
) -> Dict[str, object]:
    """Evaluate agent across multiple assets and return per-asset + equal-weight aggregate."""
    per_asset = {a.symbol: evaluate_agent_on_asset(agent, a, **kwargs) for a in assets}
    vals = list(per_asset.values())
    if not vals:
        raise ValueError("No assets provided to evaluate_agent_multi_asset.")

    agg = {
        "cumulative_log_return": float(np.mean([m.cumulative_log_return for m in vals])),
        "total_return_pct": float(np.mean([m.total_return_pct for m in vals])),
        "cagr_pct": float(np.mean([m.cagr_pct for m in vals])),
        "sharpe": float(np.mean([m.sharpe for m in vals])),
        "sortino": float(np.mean([m.sortino for m in vals])),
        "max_drawdown_pct": float(np.mean([m.max_drawdown_pct for m in vals])),
        "trade_count": int(sum(m.trade_count for m in vals)),
        "avg_trades_per_asset": float(np.mean([m.trade_count for m in vals])),
        "win_rate_pct": float(np.mean([m.win_rate_pct for m in vals])),
        "exposure_pct": float(np.mean([m.exposure_pct for m in vals])),
        "long_pct": float(np.mean([m.long_pct for m in vals])),
        "short_pct": float(np.mean([m.short_pct for m in vals])),
    }
    return {"aggregate": agg, "per_asset": per_asset}


# ---------------------------------------------------------------------------
# Benchmark Baselines
# ---------------------------------------------------------------------------

def eval_buy_and_hold(
    asset: AssetArray, cost_rate: float = 0.0012, timeframe: str = "1d"
) -> BacktestMetrics:
    def action_fn(t, pos, hold_bars, unreal, mask):
        return BUY if pos == NO_INVENTORY else HOLD

    return run_policy_backtest(
        asset, action_fn, cost_rate=cost_rate, allow_short=False, timeframe=timeframe
    )


def eval_momentum_baseline(
    asset: AssetArray,
    lookback: int = 20,
    cost_rate: float = 0.0012,
    allow_short: bool = True,
    timeframe: str = "1d",
) -> BacktestMetrics:
    """Simple causal trend baseline: long if close_t > close_{t-L}, else short/flat."""
    close = asset.close

    def action_fn(t, pos, hold_bars, unreal, mask):
        if t < lookback:
            return HOLD
        up = close[t] > close[t - lookback]
        if up:
            if pos == NO_INVENTORY:
                return BUY
            if pos == SHORT_INVENTORY:
                return BUY  # exit short first (respecting inventory masking)
            return HOLD
        else:
            if pos == NO_INVENTORY:
                return SELL if allow_short else HOLD
            if pos == LONG_INVENTORY:
                return SELL  # exit long
            return HOLD

    return run_policy_backtest(
        asset, action_fn, cost_rate=cost_rate, allow_short=allow_short, timeframe=timeframe
    )


def eval_random_baseline(
    asset: AssetArray,
    p_trade: Optional[float] = None,
    n_trials: int = 200,
    cost_rate: float = 0.0012,
    allow_short: bool = True,
    timeframe: str = "1d",
    seed: int = 0,
) -> Dict[str, object]:
    """Monte Carlo random masked policy.

    - If `p_trade is None`: uniform over all legal actions (classic random baseline).
    - If `p_trade in (0, 1]`: acts with probability `p_trade` and holds otherwise
      (turnover-matched null controlling for transaction-cost drag).
    """
    rng = np.random.default_rng(seed)
    log_rets: List[float] = []
    sharpes: List[float] = []
    trades: List[int] = []
    mdds: List[float] = []
    exposures: List[float] = []

    for _ in range(n_trials):
        def action_fn(t, pos, hold_bars, unreal, mask):
            if p_trade is None:
                return int(rng.choice(np.flatnonzero(mask)))
            if rng.random() >= p_trade:
                return HOLD
            non_hold = [a for a in (BUY, SELL) if mask[a]]
            if not non_hold:
                return HOLD
            return int(non_hold[int(rng.integers(0, len(non_hold)))])

        m = run_policy_backtest(
            asset, action_fn, cost_rate=cost_rate, allow_short=allow_short, timeframe=timeframe
        )
        log_rets.append(m.cumulative_log_return)
        sharpes.append(m.sharpe)
        trades.append(m.trade_count)
        mdds.append(m.max_drawdown_pct)
        exposures.append(m.exposure_pct)

    return {
        "n_trials": n_trials,
        "p_trade": p_trade,
        "log_returns": np.asarray(log_rets, dtype=np.float64),
        "sharpes": np.asarray(sharpes, dtype=np.float64),
        "trades": np.asarray(trades, dtype=np.float64),
        "mdds": np.asarray(mdds, dtype=np.float64),
        "exposures": np.asarray(exposures, dtype=np.float64),
    }


def eval_baselines_multi_asset(
    assets: Sequence[AssetArray],
    cost_rate: float = 0.0012,
    allow_short: bool = True,
    timeframe: str = "1d",
    matched_p_trade: Optional[float] = None,
    n_random_trials: int = 200,
    seed: int = 1234,
) -> Dict[str, object]:
    """Compute Buy & Hold, Momentum(20), Random (uniform), and Random (turnover-matched)."""
    bh = {a.symbol: eval_buy_and_hold(a, cost_rate=cost_rate, timeframe=timeframe) for a in assets}
    mom20 = {
        a.symbol: eval_momentum_baseline(
            a, lookback=20, cost_rate=cost_rate, allow_short=allow_short, timeframe=timeframe
        )
        for a in assets
    }
    mom60 = {
        a.symbol: eval_momentum_baseline(
            a, lookback=60, cost_rate=cost_rate, allow_short=allow_short, timeframe=timeframe
        )
        for a in assets
    }

    def _agg_det(d: Dict[str, BacktestMetrics]) -> Dict[str, float]:
        vs = list(d.values())
        return {
            "cumulative_log_return": float(np.mean([m.cumulative_log_return for m in vs])),
            "total_return_pct": float(np.mean([m.total_return_pct for m in vs])),
            "sharpe": float(np.mean([m.sharpe for m in vs])),
            "max_drawdown_pct": float(np.mean([m.max_drawdown_pct for m in vs])),
            "trade_count": int(sum(m.trade_count for m in vs)),
            "exposure_pct": float(np.mean([m.exposure_pct for m in vs])),
        }

    def _agg_rand(p_trade: Optional[float], s_offset: int) -> Dict[str, object]:
        per = [
            eval_random_baseline(
                a,
                p_trade=p_trade,
                n_trials=n_random_trials,
                cost_rate=cost_rate,
                allow_short=allow_short,
                timeframe=timeframe,
                seed=seed + s_offset + i,
            )
            for i, a in enumerate(assets)
        ]
        lr = np.mean([p["log_returns"] for p in per], axis=0)
        sh = np.mean([p["sharpes"] for p in per], axis=0)
        tr = np.sum([p["trades"] for p in per], axis=0)
        mdd = np.mean([p["mdds"] for p in per], axis=0)
        return {
            "p_trade": p_trade,
            "n_trials": n_random_trials,
            "cumulative_log_return_mean": float(np.mean(lr)),
            "cumulative_log_return_std": float(np.std(lr, ddof=1)),
            "sharpe_mean": float(np.mean(sh)),
            "sharpe_std": float(np.std(sh, ddof=1)),
            "max_drawdown_pct_mean": float(np.mean(mdd)),
            "trade_count_mean": float(np.mean(tr)),
            "sharpes": sh.tolist(),
            "log_returns": lr.tolist(),
        }

    out: Dict[str, object] = {
        "buy_and_hold": {
            "aggregate": _agg_det(bh),
            "per_asset": {k: v.to_summary_dict() for k, v in bh.items()},
        },
        "momentum_20": {
            "aggregate": _agg_det(mom20),
            "per_asset": {k: v.to_summary_dict() for k, v in mom20.items()},
        },
        "momentum_60": {
            "aggregate": _agg_det(mom60),
            "per_asset": {k: v.to_summary_dict() for k, v in mom60.items()},
        },
        "random_uniform": _agg_rand(None, 0),
    }
    if matched_p_trade is not None:
        out["random_matched"] = _agg_rand(float(matched_p_trade), 100)
    return out
