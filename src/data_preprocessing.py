"""Paginated OHLCV download, stationary TA-Lib feature engineering, and causal normalization."""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import ccxt
import numpy as np
import pandas as pd
import talib as tb

# 10 core stationary features mirroring original OHLC + TA-Lib indicators,
# plus 3 multi-horizon trend/volatility-regime features for feedforward MLPs.
CORE_MARKET_FEATURES: List[str] = [
    "ret_1",       # ln(close_t / close_{t-1})
    "open_rel",    # ln(open_t / close_t)
    "high_rel",    # ln(high_t / close_t)
    "low_rel",     # ln(low_t / close_t)
    "t3_rel",      # ln(T3_5 / close_t)
    "rsi",         # (RSI_14 - 50) / 50
    "ad_chg",      # delta(AD_t) / rolling_mean_20(|delta(AD)|)
    "trange_rel",  # TRANGE_t / close_t
    "stddev_rel",  # STDDEV_5 / close_t
    "wcl_rel",     # ln(WCLPRICE_t / close_t)
]

CONTEXT_MARKET_FEATURES: List[str] = [
    "ret_5",       # ln(close_t / close_{t-5})
    "ret_20",      # ln(close_t / close_{t-20})
    "vol_ratio",   # ln((STDDEV_5 / close) / (STDDEV_20 / close))
]

FEATURE_COLUMNS: List[str] = CORE_MARKET_FEATURES + CONTEXT_MARKET_FEATURES

# Indicators already bounded or self-scaled still benefit from causal z-scoring
# so all 13 channels share comparable variance across assets and regimes.
EPS = 1e-8


@dataclass(frozen=True)
class AssetArray:
    """Contiguous NumPy representation of one preprocessed asset slice."""

    symbol: str
    timestamps: np.ndarray  # int64 UTC epoch ms, shape (T,)
    features: np.ndarray    # float32 causally normalized features, shape (T, F)
    close: np.ndarray       # float64 raw unscaled close prices, shape (T,)

    def __len__(self) -> int:
        return int(self.close.shape[0])


def symbol_to_slug(symbol: str) -> str:
    return symbol.replace("/", "_").replace(":", "_")


def fetch_ohlcv_paginated(
    symbol: str,
    timeframe: str = "1d",
    since_date: str = "2017-08-01",
    until_date: Optional[str] = None,
    exchange_id: str = "binance",
    limit_per_call: int = 1000,
    max_retries: int = 5,
) -> pd.DataFrame:
    """Fetch complete historical OHLCV bars via CCXT pagination (drops still-open final bar)."""
    exchange_cls = getattr(ccxt, exchange_id)
    exchange = exchange_cls({"enableRateLimit": True})
    tf_ms = int(exchange.parse_timeframe(timeframe) * 1000)

    since_ms = int(pd.Timestamp(since_date, tz="UTC").timestamp() * 1000)
    now_ms = int(time.time() * 1000)
    end_ms = (
        int(pd.Timestamp(until_date, tz="UTC").timestamp() * 1000)
        if until_date is not None
        else now_ms
    )

    all_rows: List[list] = []
    cursor = since_ms
    while cursor < end_ms:
        batch = None
        for attempt in range(max_retries):
            try:
                batch = exchange.fetch_ohlcv(
                    symbol, timeframe, since=cursor, limit=limit_per_call
                )
                break
            except Exception:
                if attempt == max_retries - 1:
                    raise
                time.sleep(1.0 * (attempt + 1))

        if not batch:
            break

        all_rows.extend(batch)
        last_ts = int(batch[-1][0])
        if last_ts < cursor:
            break
        cursor = last_ts + tf_ms
        if len(batch) < limit_per_call and last_ts + tf_ms >= end_ms - tf_ms:
            break

    if not all_rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

    df = pd.DataFrame(
        all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    # Drop incomplete currently-forming candle and any bars beyond end_ms
    df = df[df["timestamp"] + tf_ms <= min(now_ms, end_ms)].reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(np.float64)
    df["timestamp"] = df["timestamp"].astype(np.int64)
    return df


def download_or_load_raw(
    symbols: Sequence[str],
    timeframe: str = "1d",
    raw_dir: str = "data/raw",
    since_date: str = "2017-08-01",
    exchange_id: str = "binance",
    force: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Download paginated raw OHLCV CSVs (or reuse cached files)."""
    out = Path(raw_dir)
    out.mkdir(parents=True, exist_ok=True)
    datasets: Dict[str, pd.DataFrame] = {}

    for sym in symbols:
        path = out / f"{symbol_to_slug(sym)}_{timeframe}.csv"
        if path.exists() and not force:
            df = pd.read_csv(path)
            df["timestamp"] = df["timestamp"].astype(np.int64)
            datasets[sym] = df
            continue

        df = fetch_ohlcv_paginated(
            symbol=sym,
            timeframe=timeframe,
            since_date=since_date,
            exchange_id=exchange_id,
        )
        if len(df) == 0:
            raise RuntimeError(f"No OHLCV bars returned for {sym} ({timeframe})")
        df.to_csv(path, index=False)
        datasets[sym] = df

    return datasets


def compute_stationary_features(ohlcv_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal, stationary market features from raw OHLCV bars."""
    o = ohlcv_df["open"].to_numpy(dtype=np.float64)
    h = ohlcv_df["high"].to_numpy(dtype=np.float64)
    l = ohlcv_df["low"].to_numpy(dtype=np.float64)
    c = ohlcv_df["close"].to_numpy(dtype=np.float64)
    v = ohlcv_df["volume"].to_numpy(dtype=np.float64)

    c_safe = np.maximum(c, EPS)
    log_c = np.log(c_safe)

    close_s = pd.Series(log_c, index=ohlcv_df.index)
    ret_1 = close_s.diff(1)
    ret_5 = close_s.diff(5)
    ret_20 = close_s.diff(20)

    open_rel = np.log(np.maximum(o, EPS) / c_safe)
    high_rel = np.log(np.maximum(h, EPS) / c_safe)
    low_rel = np.log(np.maximum(l, EPS) / c_safe)

    t3 = tb.T3(c, timeperiod=5, vfactor=0)
    rsi = tb.RSI(c, timeperiod=14)
    ad = tb.AD(h, l, c, v)
    trange = tb.TRANGE(h, l, c)
    stddev_5 = tb.STDDEV(c, timeperiod=5, nbdev=1)
    stddev_20 = tb.STDDEV(c, timeperiod=20, nbdev=1)
    wcl = tb.WCLPRICE(h, l, c)

    t3_rel = np.log(np.maximum(t3, EPS) / c_safe)
    t3_rel = np.where(np.isnan(t3), np.nan, t3_rel)

    rsi_norm = (rsi - 50.0) / 50.0

    ad_diff = pd.Series(ad, index=ohlcv_df.index).diff(1)
    ad_scale = ad_diff.abs().rolling(window=20, min_periods=20).mean()
    ad_chg = ad_diff / (ad_scale + EPS)

    trange_rel = trange / c_safe
    stddev_rel = stddev_5 / c_safe
    stddev20_rel = stddev_20 / c_safe
    vol_ratio = np.log((stddev_rel + 1e-6) / (stddev20_rel + 1e-6))
    vol_ratio = np.where(np.isnan(stddev_5) | np.isnan(stddev_20), np.nan, vol_ratio)

    wcl_rel = np.log(np.maximum(wcl, EPS) / c_safe)

    feats = pd.DataFrame(
        {
            "ret_1": ret_1.to_numpy(),
            "open_rel": open_rel,
            "high_rel": high_rel,
            "low_rel": low_rel,
            "t3_rel": t3_rel,
            "rsi": rsi_norm,
            "ad_chg": ad_chg.to_numpy(),
            "trange_rel": trange_rel,
            "stddev_rel": stddev_rel,
            "wcl_rel": wcl_rel,
            "ret_5": ret_5.to_numpy(),
            "ret_20": ret_20.to_numpy(),
            "vol_ratio": vol_ratio,
        },
        index=ohlcv_df.index,
    )
    return feats[FEATURE_COLUMNS]


def build_causal_asset_frame(
    ohlcv_df: pd.DataFrame,
    norm_window: int = 252,
    z_clip: float = 5.0,
) -> pd.DataFrame:
    """Compute trailing rolling z-scored features while preserving `timestamp` and `raw_close`.

    Zero look-ahead guarantee: row t depends strictly on OHLCV bars 0..t.
    """
    df = ohlcv_df.sort_values("timestamp").reset_index(drop=True)
    raw_feats = compute_stationary_features(df)

    # Strictly causal trailing rolling standardization (min_periods = norm_window)
    roll_mean = raw_feats.rolling(window=norm_window, min_periods=norm_window).mean()
    roll_std = raw_feats.rolling(window=norm_window, min_periods=norm_window).std(ddof=0)
    z_feats = ((raw_feats - roll_mean) / (roll_std + 1e-6)).clip(-z_clip, z_clip)

    out = z_feats.copy()
    out.insert(0, "raw_close", df["close"].to_numpy(dtype=np.float64))
    out.insert(0, "timestamp", df["timestamp"].to_numpy(dtype=np.int64))
    out = out.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return out


def build_asset_arrays(
    raw_datasets: Dict[str, pd.DataFrame],
    norm_window: int = 252,
    z_clip: float = 5.0,
    feature_cols: Sequence[str] = FEATURE_COLUMNS,
) -> Dict[str, AssetArray]:
    """Convert raw OHLCV DataFrames into causally normalized AssetArray objects."""
    result: Dict[str, AssetArray] = {}
    cols = list(feature_cols)
    for sym, df in raw_datasets.items():
        frame = build_causal_asset_frame(df, norm_window=norm_window, z_clip=z_clip)
        if len(frame) == 0:
            continue
        result[sym] = AssetArray(
            symbol=sym,
            timestamps=frame["timestamp"].to_numpy(dtype=np.int64),
            features=frame[cols].to_numpy(dtype=np.float32),
            close=frame["raw_close"].to_numpy(dtype=np.float64),
        )
    return result


def slice_asset_by_date(
    asset: AssetArray,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> AssetArray:
    """Slice an AssetArray on half-open UTC interval [start_date, end_date)."""
    mask = np.ones(len(asset), dtype=bool)
    if start_date is not None:
        start_ms = int(pd.Timestamp(start_date, tz="UTC").timestamp() * 1000)
        mask &= asset.timestamps >= start_ms
    if end_date is not None:
        end_ms = int(pd.Timestamp(end_date, tz="UTC").timestamp() * 1000)
        mask &= asset.timestamps < end_ms
    return AssetArray(
        symbol=asset.symbol,
        timestamps=asset.timestamps[mask],
        features=asset.features[mask],
        close=asset.close[mask],
    )


def split_assets_chronologically(
    assets: Dict[str, AssetArray],
    train_end: str,
    val_end: str,
    test_end: Optional[str] = None,
    train_start: Optional[str] = None,
    train_symbols: Optional[Sequence[str]] = None,
    eval_symbols: Optional[Sequence[str]] = None,
    min_bars: int = 64,
) -> Tuple[List[AssetArray], List[AssetArray], List[AssetArray]]:
    """Create strictly non-overlapping chronological [train, val, test] splits.

    Intervals:
        train: [train_start, train_end)
        val:   [train_end, val_end)
        test:  [val_end, test_end)
    """
    tr_syms = list(train_symbols) if train_symbols is not None else list(assets.keys())
    ev_syms = list(eval_symbols) if eval_symbols is not None else list(assets.keys())

    train_list: List[AssetArray] = []
    val_list: List[AssetArray] = []
    test_list: List[AssetArray] = []

    for sym in tr_syms:
        if sym not in assets:
            continue
        sl = slice_asset_by_date(assets[sym], start_date=train_start, end_date=train_end)
        if len(sl) >= min_bars:
            train_list.append(sl)

    for sym in ev_syms:
        if sym not in assets:
            continue
        vl = slice_asset_by_date(assets[sym], start_date=train_end, end_date=val_end)
        if len(vl) >= 32:
            val_list.append(vl)
        ts = slice_asset_by_date(assets[sym], start_date=val_end, end_date=test_end)
        if len(ts) >= 32:
            test_list.append(ts)

    return train_list, val_list, test_list


def format_date_range(asset: AssetArray) -> Tuple[str, str]:
    if len(asset) == 0:
        return ("empty", "empty")
    s = pd.Timestamp(int(asset.timestamps[0]), unit="ms", tz="UTC").strftime("%Y-%m-%d")
    e = pd.Timestamp(int(asset.timestamps[-1]), unit="ms", tz="UTC").strftime("%Y-%m-%d")
    return (s, e)
