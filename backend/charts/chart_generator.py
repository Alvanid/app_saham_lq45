from __future__ import annotations

import io
from typing import Dict, Literal, Optional

import numpy as np
import pandas as pd
import mplfinance as mpf

from backend.charts.indicators import add_indicators, trend_bullish_bearish


Timeframe = Literal["1d", "1m", "1y", "5y"]


def _df_to_ohlc_for_mpl(df: pd.DataFrame) -> pd.DataFrame:
    # mplfinance expects columns: Open High Low Close Volume
    out = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    out.index = pd.to_datetime(out.index)
    out = out.sort_index()
    return out


def generate_candlestick_chart(
    df: pd.DataFrame,
    title: str,
) -> bytes:
    """Generate candlestick + volume chart as PNG bytes."""
    ohlc = _df_to_ohlc_for_mpl(df)

    # Add a simple moving average overlay if available
    mav = None
    if "MA_14" in df.columns:
        mav = (14,)

    fig = mpf.figure(style="yahoo", figsize=(10, 6))
    buf = io.BytesIO()

    mpf.plot(
        ohlc,
        type="candle",
        volume=True,
        mav=mav,
        axtitle=title,
        fig=fig,
        show_nontrading=False,
        savefig=buf,
    )

    buf.seek(0)
    return buf.getvalue()


def generate_line_prediction_chart(
    df: pd.DataFrame,
    predicted: Optional[np.ndarray],
    title: str,
) -> Dict[str, object]:
    """Generate a lightweight prediction visualization payload.

    For now we return only metadata and the predicted last point.
    (Full line rendering can be added with Plotly in a later iteration.)
    """
    trend = trend_bullish_bearish(df)
    last_pred = None
    if predicted is not None:
        arr = np.asarray(predicted).reshape(-1)
        if len(arr) > 0:
            last_pred = float(arr[-1])

    return {
        "title": title,
        "trend": trend,
        "chart_type": "prediction_meta",
        "predicted_last": last_pred,
    }



def build_chart_response(
    symbol: str,
    timeframe: Timeframe,
    df: pd.DataFrame,
    predicted: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    df_ind = add_indicators(df)

    title = f"{symbol} | {timeframe.upper()}"
    candle_png = generate_candlestick_chart(df_ind, title=title)

    trend = trend_bullish_bearish(df_ind)

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "trend": trend,
        "candlestick_png_bytes_len": len(candle_png),
        "candlestick_png": None,
        "line_prediction": generate_line_prediction_chart(df_ind, predicted, title=title),
    }

