"""
ML Models: TFT (Temporal Fusion Transformer) + LSTM
Adaptive Pricing System — iPhone 14 E-Commerce
"""

import os
import logging
import numpy as np
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Optional

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
MODEL_DIR.mkdir(exist_ok=True)

LOOKBACK = 30
N_FEATURES = 19   # must match data_pipeline.FEATURE_COLS length


# ── Gated Residual Network (GRN) block ────────────────────────────────────────
class GRN(layers.Layer):
    """Gated Residual Network as described in the TFT paper."""

    def __init__(self, units: int, dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.dense1 = layers.Dense(units, activation="elu")
        self.dense2 = layers.Dense(units)
        self.gate   = layers.Dense(units, activation="sigmoid")
        self.drop   = layers.Dropout(dropout)
        self.proj   = layers.Dense(units)
        self.norm   = layers.LayerNormalization()

    def call(self, x, training=False):
        h  = self.dense1(x)
        h  = self.drop(h, training=training)
        h2 = self.dense2(h)
        g  = self.gate(x if x.shape[-1] == self.units else self.proj(x))
        residual = self.proj(x) if x.shape[-1] != self.units else x
        return self.norm(residual + g * h2)


# ── Variable Selection Network ────────────────────────────────────────────────
class VariableSelectionNetwork(layers.Layer):
    def __init__(self, n_vars: int, units: int, dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.n_vars = n_vars
        self.grns   = [GRN(units, dropout) for _ in range(n_vars)]
        self.softmax_grn = GRN(n_vars, dropout)

    def call(self, x, training=False):
        # x: (batch, timesteps, n_vars)
        var_outputs = tf.stack(
            [self.grns[i](x[..., i:i+1], training=training) for i in range(self.n_vars)],
            axis=-1,
        )  # (batch, timesteps, units, n_vars)
        weights = tf.nn.softmax(
            self.softmax_grn(x, training=training), axis=-1
        )  # (batch, timesteps, n_vars)
        selected = tf.reduce_sum(
            var_outputs * tf.expand_dims(weights, axis=-2), axis=-1
        )
        return selected, weights


# ── Multi-Head Self Attention ─────────────────────────────────────────────────
class InterpretableMultiHeadAttention(layers.Layer):
    def __init__(self, n_heads: int, d_model: int, dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.mha  = layers.MultiHeadAttention(
            num_heads=n_heads, key_dim=d_model // n_heads, dropout=dropout
        )
        self.norm = layers.LayerNormalization()

    def call(self, x, training=False):
        attn_out, attn_weights = self.mha(x, x, return_attention_scores=True, training=training)
        return self.norm(x + attn_out), attn_weights


# ── Full TFT Model ────────────────────────────────────────────────────────────
def build_tft_model(
    lookback: int = LOOKBACK,
    n_features: int = N_FEATURES,
    units: int = 64,
    n_heads: int = 4,
    dropout: float = 0.1,
    n_quantiles: int = 3,
) -> Model:
    """
    Temporal Fusion Transformer for demand forecasting.
    Outputs 3 quantiles: q10, q50 (median), q90
    """
    inp = keras.Input(shape=(lookback, n_features), name="input_sequence")

    # Variable Selection
    vsn = VariableSelectionNetwork(n_features, units, dropout, name="vsn")
    selected, _ = vsn(inp)                          # (batch, lookback, units)

    # LSTM Encoder
    lstm_out = layers.LSTM(units, return_sequences=True, name="lstm_encoder")(selected)
    lstm_out = layers.Dropout(dropout)(lstm_out)

    # Temporal Self-Attention
    attn_layer = InterpretableMultiHeadAttention(n_heads, units, dropout, name="mha")
    attn_out, _ = attn_layer(lstm_out)

    # GRN after attention
    grn_out = GRN(units, dropout, name="post_attn_grn")(attn_out)
    grn_out = layers.LayerNormalization()(lstm_out + grn_out)   # residual

    # Pool over time → final context vector
    context = layers.GlobalAveragePooling1D()(grn_out)          # (batch, units)

    # Output head — predict q10, q50, q90
    out = layers.Dense(units // 2, activation="relu")(context)
    out = layers.Dropout(dropout)(out)
    output = layers.Dense(n_quantiles, name="quantile_output")(out)

    model = Model(inputs=inp, outputs=output, name="TFT")
    return model


# ── Quantile Loss ─────────────────────────────────────────────────────────────
def quantile_loss(quantiles):
    """Pinball loss for probabilistic forecasting."""
    def loss(y_true, y_pred):
        losses = []
        for i, q in enumerate(quantiles):
            err = y_true - y_pred[:, i:i+1]
            losses.append(tf.maximum(q * err, (q - 1) * err))
        return tf.reduce_mean(tf.concat(losses, axis=1))
    return loss


# ── Baseline LSTM Model ───────────────────────────────────────────────────────
def build_lstm_model(
    lookback: int = LOOKBACK,
    n_features: int = N_FEATURES,
    units: int = 64,
    dropout: float = 0.1,
) -> Model:
    model = keras.Sequential([
        keras.Input(shape=(lookback, n_features)),
        layers.LSTM(units, return_sequences=True),
        layers.Dropout(dropout),
        layers.LSTM(units // 2),
        layers.Dropout(dropout),
        layers.Dense(32, activation="relu"),
        layers.Dense(1),
    ], name="LSTM_Baseline")
    return model


# ── Trainer ───────────────────────────────────────────────────────────────────
class PricingModelTrainer:
    QUANTILES = [0.1, 0.5, 0.9]

    def __init__(self, model_type: str = "TFT"):
        self.model_type = model_type
        self.model: Optional[Model] = None
        self.scaler: Optional[MinMaxScaler] = None
        self.metrics: Dict = {}

    def build(self, lookback=LOOKBACK, n_features=N_FEATURES):
        if self.model_type == "TFT":
            self.model = build_tft_model(lookback, n_features)
            self.model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                loss=quantile_loss(self.QUANTILES),
            )
        else:
            self.model = build_lstm_model(lookback, n_features)
            self.model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        logger.info(f"Built {self.model_type} model: {self.model.count_params():,} params")
        return self

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 50,
        batch_size: int = 32,
    ):
        if self.model_type == "TFT":
            # Tile y to 3 quantile columns
            y_train_q = np.tile(y_train, (1, 3)) if y_train.ndim == 2 else np.column_stack([y_train]*3)
            y_val_q   = np.tile(y_val,   (1, 3)) if y_val.ndim   == 2 else np.column_stack([y_val  ]*3)
        else:
            y_train_q, y_val_q = y_train, y_val

        callbacks = [
            keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5, min_lr=1e-5),
            keras.callbacks.ModelCheckpoint(
                str(MODEL_DIR / f"{self.model_type}_best.keras"),
                save_best_only=True,
            ),
        ]

        history = self.model.fit(
            X_train, y_train_q,
            validation_data=(X_val, y_val_q),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1,
        )
        return history

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        preds = self.model.predict(X_test, verbose=0)
        if self.model_type == "TFT":
            y_pred = preds[:, 1]    # median (q50)
        else:
            y_pred = preds.flatten()

        y_true = y_test.flatten() if y_test.ndim > 1 else y_test

        mae  = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        r2   = float(r2_score(y_true, y_pred))
        # MAPE (avoid div-by-zero)
        mask = y_true != 0
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.any() else 0.0

        self.metrics = {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape}
        logger.info(
            f"{self.model_type} | MAE={mae:.4f} RMSE={rmse:.4f} R²={r2:.4f} MAPE={mape:.2f}%"
        )
        return self.metrics

    def save(self, version: str = "v1.0"):
        path = MODEL_DIR / f"{self.model_type}_{version}"
        self.model.save(str(path) + ".keras")
        with open(str(path) + "_scaler.pkl", "wb") as f:
            pickle.dump(self.scaler, f)
        logger.info(f"Saved model → {path}")

    def load(self, version: str = "v1.0"):
        path = MODEL_DIR / f"{self.model_type}_{version}"
        custom_objects = {"GRN": GRN, "VariableSelectionNetwork": VariableSelectionNetwork,
                          "InterpretableMultiHeadAttention": InterpretableMultiHeadAttention}
        self.model = keras.models.load_model(
            str(path) + ".keras",
            custom_objects=custom_objects,
            compile=False,
        )
        scaler_path = str(path) + "_scaler.pkl"
        if os.path.exists(scaler_path):
            with open(scaler_path, "rb") as f:
                self.scaler = pickle.load(f)
        logger.info(f"Loaded model ← {path}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns (q10, q50, q90) or single prediction."""
        preds = self.model.predict(X, verbose=0)
        return preds
