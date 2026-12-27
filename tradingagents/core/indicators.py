"""Công thức chỉ báo kỹ thuật, dùng chung cho agent phân tích và Alpha-GPT."""

import numpy as np
import pandas as pd


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def _compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _compute_vwma(close: pd.Series, volume: pd.Series, window: int = 20) -> pd.Series:
    pv = close * volume
    return pv.rolling(window).sum() / volume.rolling(window).sum().replace(0, np.nan)


def _compute_mfi(high: pd.Series, low: pd.Series, close: pd.Series,
                 volume: pd.Series, period: int = 14) -> pd.Series:
    typical_price = (high + low + close) / 3
    raw_money_flow = typical_price * volume
    tp_diff = typical_price.diff()

    positive_flow = raw_money_flow.where(tp_diff > 0, 0.0)
    negative_flow = raw_money_flow.where(tp_diff < 0, 0.0)

    pos_sum = positive_flow.rolling(period).sum()
    neg_sum = negative_flow.rolling(period).sum().abs()

    mfr = pos_sum / (neg_sum + 1e-9)
    return 100 - (100 / (1 + mfr))


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính tất cả technical indicators cho một ticker (single-ticker DataFrame).
    Input: DataFrame với index là dates, cột gồm open/high/low/close/volume.
    """
    df = df.copy().sort_index()
    close  = df["close"]
    high   = df["high"]
    low    = df["low"]
    volume = df["volume"]

    # vwap (xấp xỉ daily)
    df["vwap"] = (high + low + close) / 3

    # Moving averages
    df["sma_5"]   = close.rolling(5).mean()
    df["sma_20"]  = close.rolling(20).mean()
    df["sma_50"]  = close.rolling(50).mean()
    df["sma_200"] = close.rolling(200).mean()
    df["ema_10"]  = close.ewm(span=10, adjust=False).mean()

    # Momentum
    df["momentum_3"]  = close.diff(3)
    df["momentum_10"] = close.diff(10)

    # RSI
    df["rsi_14"] = _compute_rsi(close, 14)

    # MACD
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    df["macd"]        = ema_12 - ema_26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]

    # Bollinger Bands
    std20 = close.rolling(20).std()
    df["bb_middle"] = df["sma_20"]
    df["bb_upper"]  = df["sma_20"] + 2 * std20
    df["bb_lower"]  = df["sma_20"] - 2 * std20

    # OBV
    direction = np.sign(close.diff())
    df["obv"] = (direction * volume).fillna(0).cumsum()

    # adv20
    df["adv20"] = (close * volume).rolling(20).mean()

    # returns
    df["returns"] = close.pct_change(1)

    # ATR
    df["atr_14"] = _compute_atr(high, low, close, 14)

    # VWMA
    df["vwma_20"] = _compute_vwma(close, volume, 20)

    # MFI
    df["mfi_14"] = _compute_mfi(high, low, close, volume, 14)

    return df
