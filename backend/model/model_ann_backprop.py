from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from backend.model.model_ann_interface import ANNArtifacts, PredictResult
from backend.services.model_ann import ANNConfig, load_ann
from backend.services.preprocessing import inverse_transform_values


@dataclass(frozen=True)
class BackpropANNConfig:
    """Configuration for inference using a backprop ANN model.

    Training is implemented in backend/services/model_ann.py.
    """

    model_dir: str = "saved_models"


def _load_minmax_scaler_from_npz(scaler_path: str):
    """Reconstruct sklearn MinMaxScaler from saved npz.

    This project saves scaler stats as:
      - min_ : ndarray shape (1,)
      - scale_ : ndarray shape (1,)

    Returns a scaler-like object with .transform/.inverse_transform
    by using sklearn's MinMaxScaler reconstruction.
    """

    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler not found: {scaler_path}")

    import numpy as _np
    from sklearn.preprocessing import MinMaxScaler

    scaler_art = _np.load(scaler_path)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.min_ = scaler_art["min_"]
    scaler.scale_ = scaler_art["scale_"]
    return scaler


class BackpropANNModel:
    """Inference helper for a trained ANN + MinMax scaler.

    It takes a series of close prices, scales using the stored scaler,
    feeds the latest window into the ANN, and inverse-transforms the
    predicted value.
    """

    def __init__(self, cfg: BackpropANNConfig = BackpropANNConfig()):
        self.cfg = cfg

    def get_artifacts(self, symbol: str) -> ANNArtifacts:
        model_path = os.path.join(self.cfg.model_dir, f"{symbol}_best.h5")
        scaler_path = os.path.join(self.cfg.model_dir, f"{symbol}_scaler_minmax.npz")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler not found: {scaler_path}")

        return ANNArtifacts(symbol=symbol, model_path=model_path, scaler_path=scaler_path)

    def predict_next_close(
        self,
        symbol: str,
        close_series: np.ndarray,
        window_size: int,
        last_close: Optional[float] = None,
    ) -> PredictResult:
        symbol = symbol.strip().upper()

        artifacts = self.get_artifacts(symbol)
        model_cfg = ANNConfig(window_size=window_size, model_dir=self.cfg.model_dir)

        # Load model + scaler
        model = load_ann(symbol=symbol, model_dir=self.cfg.model_dir)
        scaler = _load_minmax_scaler_from_npz(artifacts.scaler_path)

        close_series = np.asarray(close_series, dtype=float).reshape(-1)
        if len(close_series) < window_size:
            raise ValueError(
                f"close_series length ({len(close_series)}) must be >= window_size ({window_size})"
            )

        if last_close is None:
            last_close = float(close_series[-1])

        # Scale and take latest window
        scaled = scaler.transform(close_series.reshape(-1, 1)).reshape(-1)
        window = scaled[-window_size:]
        X_window = window.reshape(1, window_size, 1)

        y_pred_scaled = model.predict(X_window, verbose=0).reshape(-1)
        y_pred = float(np.asarray(inverse_transform_values(y_pred_scaled, scaler=scaler)).reshape(-1)[0])

        delta = y_pred - last_close
        delta_pct = delta / (last_close + 1e-12) * 100.0

        return PredictResult(
            symbol=symbol,
            y_pred=y_pred,
            delta=delta,
            delta_pct=delta_pct,
        )

