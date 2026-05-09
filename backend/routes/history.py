from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["history"])


@router.get("/history")
def get_history() -> dict:
    # Placeholder: real implementation will use DB for prediction/trading history.
    return {
        "ok": True,
        "history": [],
    }

