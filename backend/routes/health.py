from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> dict:
    """Health check endpoint. 

    Future: validate environment, model loading, db connectivity.
    """

    return {
        "ok": True,
        "service": "lq45-ann",
        "status": "running",
    }

