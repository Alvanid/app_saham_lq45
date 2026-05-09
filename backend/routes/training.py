from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["training"])


@router.post("/train-model")
def train_model() -> dict:
    # Placeholder: real implementation will be added later.
    return {
        "ok": True,
        "message": "training_not_implemented_yet",
    }

