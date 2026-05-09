from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from backend.services.data_yfinance import YahooConfig, fetch_ohlcv
from backend.services.model_ann import ANNConfig, train_ann
from backend.services.preprocessing import (
    fit_scaler,
    inverse_transform_values,
    make_sliding_windows,
    transform_series,
)


@dataclass(frozen=True)
class TrainingResult:
    symbol: str
    mse: float
    rmse: float
    mae: float
    accuracy: float
    model_path: str


def _accuracy_like(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """A pragmatic accuracy definition for regression.

    Accuracy = % of points where relative error <= 5%.
    """
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    rel = np.abs(y_true - y_pred) / (np.abs(y_true) + eps)
    return float(np.mean(rel <= 0.05) * 100.0)


def train_for_symbol(
    symbol: str,
    window_size: int = 30,
    model_cfg: ANNConfig = ANNConfig(),
    yahoo_cfg: YahooConfig = YahooConfig(),
    period: str = "5y",
) -> TrainingResult:
    df = fetch_ohlcv(symbol=symbol, period=period, interval="1d", cfg=yahoo_cfg)
    close = df["Close"].astype(float).values

    # Fit scaler on training only; for simplicity use all then split (stable for now)
    scaler = fit_scaler(close)
    scaled = transform_series(close, scaler)

    X, y = make_sliding_windows(scaled_series=scaled, window_size=window_size)

    # Train/val/test split (chronological)
    n = len(X)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train : n_train + n_val], y[n_train : n_train + n_val]
    X_test, y_test = X[n_train + n_val :], y[n_train + n_val :]

    # Ensure cfg matches window
    cfg = ANNConfig(
        window_size=window_size,
        n_features=1,
        hidden1=model_cfg.hidden1,
        hidden2=model_cfg.hidden2,
        lr=model_cfg.lr,
        batch_size=model_cfg.batch_size,
        epochs=model_cfg.epochs,
        model_dir=model_cfg.model_dir,
    )

    model, best_path = train_ann(
        cfg=cfg,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        symbol=symbol,
    )

    # Evaluate on test set
    y_pred_scaled = model.predict(X_test, verbose=0).reshape(-1)
    y_pred = inverse_transform_values(y_pred_scaled, scaler=scaler)
    y_true = inverse_transform_values(y_test, scaler=scaler)

    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    accuracy = _accuracy_like(y_true, y_pred)

    # Save scaler (numpy approach)
    scaler_path = os.path.join(cfg.model_dir, f"{symbol}_scaler_minmax.npz")
    np.savez(
        scaler_path,
        min_=scaler.min_,
        scale_=scaler.scale_,
        feature_range_min=0,
        feature_range_max=1,
    )

    return TrainingResult(
        symbol=symbol,
        mse=mse,
        rmse=rmse,
        mae=mae,
        accuracy=accuracy,
        model_path=best_path,
    )

