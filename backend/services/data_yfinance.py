from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import pandas as pd
import yfinance as yf


@dataclass(frozen=True)
class YahooConfig:
    cache_dir: str = "datasets"
    ttl_seconds: int = 3600 * 24  # 1 day


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _cache_path(cache_dir: str, symbol: str) -> str:
    safe = symbol.replace("/", "_")
    return os.path.join(cache_dir, f"{safe}.parquet")


def _is_cache_fresh(path: str, ttl_seconds: int) -> bool:
    if not os.path.exists(path):
        return False
    age = time.time() - os.path.getmtime(path)
    return age < ttl_seconds


def fetch_ohlcv(
    symbol: str,
    period: str = "5y",
    interval: str = "1d",
    cfg: YahooConfig = YahooConfig(),
) -> pd.DataFrame:
    """Fetch OHLCV from Yahoo Finance.

    Returns DataFrame with columns: Open, High, Low, Close, Volume (and index DatetimeIndex).
    """
    symbol = symbol.strip().upper()
    _ensure_dir(cfg.cache_dir)
    cache_path = _cache_path(cfg.cache_dir, symbol)

    if _is_cache_fresh(cache_path, cfg.ttl_seconds):
        df = pd.read_parquet(cache_path)
        df.index = pd.to_datetime(df.index)
        return df

    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval, auto_adjust=False)
    if df is None or df.empty:
        raise ValueError(f"No data fetched for {symbol} (period={period}, interval={interval}).")

    # Keep only required columns if present
    needed = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in yfinance response for {symbol}: {missing}")

    df = df[needed].copy()

    # Cache
    df.to_parquet(cache_path)
    return df


def timeframe_to_yfinance(period: str) -> Tuple[str, str]:
    """Map timeframe to yfinance period/interval."""
    tf = period.strip().lower()
    if tf == "1d":
        return "5d", "1h"  # fallback: yfinance may not support enough 1m for all symbols
    if tf == "1m":
        return "1mo", "1d"
    if tf == "1y":
        return "1y", "1d"
    if tf == "5y":
        return "5y", "1d"
    raise ValueError("invalid_timeframe")

