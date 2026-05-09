from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


@dataclass(frozen=True)
class ANNConfig:
    window_size: int = 30
    n_features: int = 1
    hidden1: int = 64
    hidden2: int = 32
    lr: float = 1e-3
    batch_size: int = 32
    epochs: int = 100
    model_dir: str = "saved_models"


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def build_ann(cfg: ANNConfig) -> keras.Model:
    inputs = keras.Input(shape=(cfg.window_size, cfg.n_features), name="series_window")

    x = layers.Flatten()(inputs)
    x = layers.Dense(cfg.hidden1, activation="relu")(x)
    x = layers.Dense(cfg.hidden2, activation="relu")(x)
    outputs = layers.Dense(1, activation="linear")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="lq45_ann_backprop")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=cfg.lr), loss="mse")
    return model


def train_ann(
    cfg: ANNConfig,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    symbol: str = "GENERIC",
) -> Tuple[keras.Model, str]:
    """Train ANN with early stopping + checkpoint.

    Returns: (model, best_model_path)
    """
    _ensure_dir(cfg.model_dir)

    model = build_ann(cfg)

    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss" if X_val is not None else "loss",
            patience=10,
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(cfg.model_dir, f"{symbol}_best.h5"),
            monitor="val_loss" if X_val is not None else "loss",
            save_best_only=True,
            save_weights_only=False,
        ),
    ]

    best_path = os.path.join(cfg.model_dir, f"{symbol}_best.h5")

    if X_val is None or y_val is None:
        model.fit(
            X_train,
            y_train,
            validation_split=0.2,
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            callbacks=callbacks,
            verbose=0,
        )
    else:
        model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            callbacks=callbacks,
            verbose=0,
        )

    # Ensure best weights exist
    if os.path.exists(best_path):
        model = keras.models.load_model(best_path, compile=False)
        # recompile for inference consistency if needed
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=cfg.lr), loss="mse")

    return model, best_path


def load_ann(symbol: str, model_dir: str = "saved_models") -> keras.Model:
    path = os.path.join(model_dir, f"{symbol}_best.h5")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    model = keras.models.load_model(path, compile=False)
    # compile not strictly necessary for predict
    return model


@tf.function
def _predict_tf(model: keras.Model, X: tf.Tensor) -> tf.Tensor:
    return model(X, training=False)


def predict_next(model: keras.Model, X_window: np.ndarray) -> float:
    """Predict next value given window.

    X_window shape: (window_size, n_features) or (1, window_size, n_features)
    """
    if X_window.ndim == 2:
        X_window = X_window.reshape(1, X_window.shape[0], X_window.shape[1])

    y = model.predict(X_window, verbose=0)
    return float(y.reshape(-1)[0])

