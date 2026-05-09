from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["predict"])


@router.get("/predict/{symbol}")
def predict(symbol: str) -> dict:
    # Placeholder: real implementation will be added later.
    symbol = symbol.strip().upper()
    return {
        "ok": True,
        "symbol": symbol,
        "prediction": None,
        "message": "model_not_loaded_yet",
    }

