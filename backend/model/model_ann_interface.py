from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class ANNArtifacts:
    """Container for artifacts produced by training."""

    symbol: str
    model_path: str
    scaler_path: str


@dataclass(frozen=True)
class PredictResult:
    symbol: str
    y_pred: float
    delta: float
    delta_pct: float


class ANNModelInterface:
    """Abstract interface for ANN-based time series models."""

    def predict_next_close(
        self,
        symbol: str,
        close_series: np.ndarray,
        window_size: int,
        last_close: Optional[float] = None,
    ) -> PredictResult:
        raise NotImplementedError

