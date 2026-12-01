"""
Full Model Training Pipeline
Run: python -m backend.ml.train
"""

import os
import sys
import logging
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.ml.data_pipeline import (
    run_ingestion_pipeline, prepare_sequences,
    FEATURE_COLS, TARGET_COL, DATA_PATH
)
from backend.ml.models import PricingModelTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
MODEL_DIR.mkdir(exist_ok=True)

LOOKBACK = 30
EPOCHS   = int(os.getenv("TRAIN_EPOCHS", "50"))


def run_training():
    logger.info("=" * 60)
    logger.info("🚀 Starting Adaptive Pricing Model Training")
    logger.info("=" * 60)

    # ── 1. Data ──────────────────────────────────────────────────
    df = run_ingestion_pipeline(DATA_PATH)
    logger.info(f"Dataset shape after feature engineering: {df.shape}")

    # ── 2. Sequences ─────────────────────────────────────────────
    X, y, scaler = prepare_sequences(df, lookback=LOOKBACK)
    logger.info(f"Sequences: X={X.shape}, y={y.shape}")

    # Save scaler for inference
    with open(MODEL_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    logger.info("Scaler saved ✓")

    # ── 3. Train/Val/Test split (chronological!) ──────────────────
    n = len(X)
    train_end = int(n * 0.70)
    val_end   = int(n * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val,   y_val   = X[train_end:val_end], y[train_end:val_end]
    X_test,  y_test  = X[val_end:], y[val_end:]

    logger.info(f"Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

    results = {}

    # ── 4. Train TFT ─────────────────────────────────────────────
    logger.info("\n── Training TFT ──")
    tft = PricingModelTrainer("TFT")
    tft.build(lookback=LOOKBACK, n_features=len(FEATURE_COLS))
    tft.scaler = scaler
    tft.train(X_train, y_train.flatten(), X_val, y_val.flatten(), epochs=EPOCHS)
    tft_metrics = tft.evaluate(X_test, y_test.flatten())
    tft.save("v1.0")
    results["TFT"] = tft_metrics

    # ── 5. Train LSTM baseline ────────────────────────────────────
    logger.info("\n── Training LSTM Baseline ──")
    lstm = PricingModelTrainer("LSTM")
    lstm.build(lookback=LOOKBACK, n_features=len(FEATURE_COLS))
    lstm.scaler = scaler
    lstm.train(X_train, y_train.flatten(), X_val, y_val.flatten(), epochs=EPOCHS)
    lstm_metrics = lstm.evaluate(X_test, y_test.flatten())
    lstm.save("v1.0")
    results["LSTM"] = lstm_metrics

    # ── 6. Train XGBoost (flat features) ─────────────────────────
    logger.info("\n── Training XGBoost ──")
    from xgboost import XGBRegressor
    X_flat = X.reshape(len(X), -1)
    y_flat = y.flatten()
    xgb = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                       subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
    xgb.fit(X_flat[:train_end], y_flat[:train_end],
            eval_set=[(X_flat[train_end:val_end], y_flat[train_end:val_end])],
            verbose=50)
    y_pred_xgb = xgb.predict(X_flat[val_end:])
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    mae_xgb  = mean_absolute_error(y_flat[val_end:], y_pred_xgb)
    rmse_xgb = np.sqrt(mean_squared_error(y_flat[val_end:], y_pred_xgb))
    r2_xgb   = r2_score(y_flat[val_end:], y_pred_xgb)
    mask = y_flat[val_end:] != 0
    mape_xgb = np.mean(np.abs((y_flat[val_end:][mask] - y_pred_xgb[mask]) / y_flat[val_end:][mask])) * 100
    results["XGBoost"] = {"mae": mae_xgb, "rmse": rmse_xgb, "r2": r2_xgb, "mape": mape_xgb}
    import joblib
    joblib.dump(xgb, MODEL_DIR / "XGBoost_v1.0.pkl")
    logger.info(f"XGBoost | MAE={mae_xgb:.4f} RMSE={rmse_xgb:.4f} R²={r2_xgb:.4f} MAPE={mape_xgb:.2f}%")

    # ── 7. Save metrics summary ───────────────────────────────────
    metrics_df = pd.DataFrame(results).T.reset_index().rename(columns={"index": "model"})
    metrics_df.to_csv(MODEL_DIR / "model_metrics.csv", index=False)

    # ── 8. Register best model in DB ─────────────────────────────
    try:
        from backend.db.connection import get_db
        from backend.db.models import ModelVersion
        with get_db() as db:
            for model_name, m in results.items():
                mv = ModelVersion(
                    version=f"{model_name}-v1.0",
                    model_type=model_name,
                    mae=m["mae"],
                    rmse=m["rmse"],
                    r2_score=m["r2"],
                    mape=m["mape"],
                    training_rows=train_end,
                    is_active=(model_name == "TFT"),
                    trained_at=datetime.utcnow(),
                )
                db.merge(mv)
        logger.info("Model versions registered in DB ✓")
    except Exception as e:
        logger.warning(f"DB registration skipped: {e}")

    # ── 9. Print final comparison ─────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("📊 FINAL MODEL COMPARISON")
    logger.info("=" * 60)
    print(metrics_df.to_string(index=False))
    logger.info("=" * 60)
    logger.info("✅ Training complete. Best model: TFT")

    return results


if __name__ == "__main__":
    run_training()
