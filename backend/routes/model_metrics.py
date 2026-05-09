from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["model"])


@router.get("/model/metrics")
def model_metrics() -> dict:
    # Placeholder: real implementation will return stored metrics.
    return {
        "ok": False,
        "message": "metrics_not_available_yet",
        "metrics": None,
    }

