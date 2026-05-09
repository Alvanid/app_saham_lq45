from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["charts"])


@router.get("/chart/{symbol}/{timeframe}")
def chart(symbol: str, timeframe: str) -> dict:
    symbol = symbol.strip().upper()
    tf = timeframe.strip().lower()
    allowed = {"1d": "1d", "1m": "1m", "1y": "1y", "5y": "5y", "1D": "1d", "1M": "1m", "1Y": "1y", "5Y": "5y"}

    tf_norm = allowed.get(timeframe, None)
    if tf_norm is None:
        return {
            "ok": False,
            "symbol": symbol,
            "timeframe": timeframe,
            "message": "invalid_timeframe",
        }

    # Placeholder chart payload (to be replaced by real candlestick/indicators).
    return {
        "ok": True,
        "symbol": symbol,
        "timeframe": tf_norm,
        "chart": {
            "type": "line",
            "data_points": [],
            "indicators": {},
        },
    }

