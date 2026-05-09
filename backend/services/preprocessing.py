from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from sklearn.preprocessing import MinMaxScaler


@dataclass(frozen=True)
class PreprocessConfig:
    window_size: int = 30
    feature_col: str = "Close"
    target_col: str = "Close"


def fit_scaler(train_series: np.ndarray) -> MinMaxScaler:
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_series.reshape(-1, 1))
    return scaler


def transform_series(series: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    return scaler.transform(series.reshape(-1, 1)).reshape(-1)


def inverse_transform_values(values_1d: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    return scaler.inverse_transform(values_1d.reshape(-1, 1)).reshape(-1)


def make_sliding_windows(
    scaled_series: np.ndarray,
    window_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create X, y for next-step prediction.

    X shape: (n_samples, window_size, 1)
    y shape: (n_samples,)
    """
    if len(scaled_series) <= window_size:
        raise ValueError("Series length must be > window_size")

    xs = []
    ys = []
    for i in range(window_size, len(scaled_series)):
        xs.append(scaled_series[i - window_size : i])
        ys.append(scaled_series[i])

    X = np.array(xs, dtype=np.float32).reshape(-1, window_size, 1)
    y = np.array(ys, dtype=np.float32)
    return X, y

