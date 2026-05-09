from __future__ import annotations

from backend.model.model_ann_backprop import BackpropANNConfig, BackpropANNModel


def get_model(kind: str = "ann_backprop", **kwargs):
    kind = (kind or "").strip().lower()

    if kind in {"ann_backprop", "backprop", "ann"}:
        cfg = BackpropANNConfig(**kwargs)
        return BackpropANNModel(cfg=cfg)

    raise ValueError(f"Unknown model kind: {kind}")

