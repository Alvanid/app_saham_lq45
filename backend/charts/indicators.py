from __future__ import annotations

import pandas as pd


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add MA/EMA/RSI/MACD/Bollinger indicators to a OHLCV dataframe."""
    if df.empty:
        return df

    out = df.copy()
    close = out["Close"].astype(float)

    # Moving Average & Exponential Moving Average
    out["MA_14"] = close.rolling(14).mean()
    out["EMA_14"] = close.ewm(span=14, adjust=False).mean()

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    out["RSI_14"] = 100 - (100 / (1 + rs))

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out["MACD"] = macd
    out["MACD_signal"] = signal
    out["MACD_hist"] = macd - signal

    # Bollinger Bands (20, 2)
    mid = close.rolling(20).mean()
    std = close.rolling(20).std(ddof=0)
    out["BB_upper"] = mid + 2 * std
    out["BB_lower"] = mid - 2 * std

    return out


def trend_bullish_bearish(df: pd.DataFrame) -> str:
    if df.empty or "MA_14" not in df.columns or df["MA_14"].isna().all():
        return "unknown"

    last_close = float(df["Close"].iloc[-1])
    last_ma = float(df["MA_14"].iloc[-1])
    return "bullish" if last_close > last_ma else "bearish"

