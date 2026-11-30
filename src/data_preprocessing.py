"""Market data acquisition, TA-Lib technical indicator extraction, and MinMax scaling."""

from pathlib import Path
from typing import Tuple

import ccxt
import pandas as pd
import talib as tb
from sklearn.preprocessing import MinMaxScaler

from .config import TDQNConfig

FEATURE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "T3",
    "RSI",
    "AD",
    "TRANGE",
    "STDDEV",
    "WCLPRICE",
]


def fetch_ohlcv_dataframe(
    symbol: str,
    timeframe: str = "1d",
    limit: int = 1000,
    exchange_id: str = "binance",
) -> pd.DataFrame:
    """Fetch daily OHLCV candlestick data from a cryptocurrency exchange via CCXT."""
    exchange_cls = getattr(ccxt, exchange_id)
    exchange = exchange_cls()
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
    df = pd.DataFrame(
        ohlcv, columns=["datetime", "open", "high", "low", "close", "volume"]
    )
    return df.drop(columns=["datetime"])


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 6 low-multicollinearity TA-Lib indicators from OHLCV data.

    Indicators:
        - T3: Triple Exponential Moving Average (smoothed trend)
        - RSI: Relative Strength Index (momentum oscillator)
        - AD: Chaikin Accumulation/Distribution Line (volume-flow pressure)
        - TRANGE: True Range (single-bar volatility)
        - STDDEV: Rolling Standard Deviation (statistical volatility)
        - WCLPRICE: Weighted Close Price (bar average price)
    """
    t3 = tb.T3(df["close"], timeperiod=5, vfactor=0)
    rsi = tb.RSI(df["close"], timeperiod=14)
    ad = tb.AD(df["high"], df["low"], df["close"], df["volume"])
    trange = tb.TRANGE(df["high"], df["low"], df["close"])
    stddev = tb.STDDEV(df["close"], timeperiod=5, nbdev=1)
    wclprice = tb.WCLPRICE(df["high"], df["low"], df["close"])

    return pd.concat(
        [t3, rsi, ad, trange, stddev, wclprice],
        axis=1,
        join="inner",
    ).set_axis(["T3", "RSI", "AD", "TRANGE", "STDDEV", "WCLPRICE"], axis=1)


def preprocess_features(
    ohlcv_df: pd.DataFrame,
    warmup_bars: int = 30,
) -> pd.DataFrame:
    """Assemble 10 market features, strip indicator warmup NaNs, and apply MinMax scaling.

    Zero entries produced by MinMax scaling are replaced with each column's mean
    to avoid degenerate zero prices during log-return calculations.
    """
    indicators = compute_technical_indicators(ohlcv_df)
    raw = pd.concat(
        [ohlcv_df[["open", "high", "low", "close"]], indicators],
        axis=1,
        join="inner",
    )

    # Drop indicator warmup window and any remaining NaN rows before scaling
    raw = raw.iloc[warmup_bars:].dropna().reset_index(drop=True)

    scaler = MinMaxScaler()
    scaled = pd.DataFrame(scaler.fit_transform(raw), columns=FEATURE_COLUMNS)

    for col in FEATURE_COLUMNS:
        col_mean = scaled[col].mean()
        scaled[col] = scaled[col].replace(0.0, col_mean if col_mean > 0 else 1e-6)

    return scaled


def prepare_datasets(
    config: TDQNConfig,
    output_dir: str = "data",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch, preprocess, and persist train (LRC/USDT) and test (BTC/USDT) datasets."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_raw = fetch_ohlcv_dataframe(
        config.train_symbol, config.timeframe, config.ohlcv_limit
    )
    test_raw = fetch_ohlcv_dataframe(
        config.test_symbol, config.timeframe, config.ohlcv_limit
    )

    train_df = preprocess_features(train_raw, warmup_bars=config.warmup_bars)
    test_df = preprocess_features(test_raw, warmup_bars=config.warmup_bars)

    train_df.to_csv(out / "train_features.csv")
    test_df.to_csv(out / "test_features.csv")
    return train_df, test_df


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load a preprocessed feature CSV file."""
    return pd.read_csv(csv_path, index_col=0)
