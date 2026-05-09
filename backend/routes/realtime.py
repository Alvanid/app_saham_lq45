from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["realtime"])


@router.get("/predict/{symbol}")
def realtime_predict(symbol: str) -> dict:
    # Keep consistent with /predict implementation.
    symbol = symbol.strip().upper()
    return {
        "ok": True,
        "symbol": symbol,
        "prediction": None,
        "message": "model_not_loaded_yet",
    }

