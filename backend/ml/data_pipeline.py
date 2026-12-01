"""
Data Ingestion & Preprocessing Pipeline
Loads CSV → cleans → engineers features → stores in PostgreSQL
"""

import os
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Tuple

from backend.db.connection import get_db
from backend.db.models import PricingRecord

logger = logging.getLogger(__name__)

DATA_PATH = Path(os.getenv("DATA_PATH", "data/iPhone14_256GB_DailyDataset.csv"))


# ── 1. Load ────────────────────────────────────────────────────────────────────
def load_raw_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df)} rows from {path}")
    return df


# ── 2. Clean ───────────────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Normalise column names
    df.columns = [c.strip().lower().replace(" ", "_").replace("(", "").replace(")", "")
                  .replace("/", "_").replace("₹", "inr") for c in df.columns]

    # Parse dates (two formats present in dataset)
    df["date"] = pd.to_datetime(df["date"], infer_datetime_format=True, errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    # Keep only rows that have a valid price
    df = df[df["price_inr"].notna() & (df["price_inr"] > 0)]

    # Fill basic numerics
    df["discount_%"] = pd.to_numeric(df["discount_%"], errors="coerce").fillna(0.0)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(df["rating"].median() if "rating" in df else 4.5)
    df["customer_reviews_count"] = pd.to_numeric(df["customer_reviews_count"], errors="coerce").fillna(0)
    df["units_sold"] = pd.to_numeric(df["units_sold"], errors="coerce").fillna(0)

    # Categorical fillna
    df["availability"] = df["availability"].fillna("Unknown")
    df["seller___source"] = df["seller___source"].fillna("Unknown")
    df["price_type"] = df["price_type"].fillna("Regular Price")

    # Simulate competitor price (mean ± 3% noise) where missing
    if "competitor_price" not in df.columns or df["competitor_price"].isna().all():
        rng = np.random.default_rng(42)
        df["competitor_price"] = df["price_inr"] * (
            1 + rng.normal(0, 0.03, len(df))
        )
    else:
        df["competitor_price"] = pd.to_numeric(df["competitor_price"], errors="coerce")
        mask = df["competitor_price"].isna()
        rng = np.random.default_rng(42)
        df.loc[mask, "competitor_price"] = df.loc[mask, "price_inr"] * (
            1 + rng.normal(0, 0.03, mask.sum())
        )

    logger.info(f"After cleaning: {len(df)} rows")
    return df


# ── 3. Feature Engineering ─────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Time features
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["day_of_year"] = df["date"].dt.dayofyear
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

    # Festival / promo flag
    df["is_festival"] = (df["price_type"] == "Festival Offer").astype(int)
    df["is_clearance"] = (df["price_type"] == "Clearance Sale").astype(int)
    df["is_in_stock"] = (df["availability"] == "In Stock").astype(int)

    # Seller encoding
    seller_map = {s: i for i, s in enumerate(df["seller___source"].unique())}
    df["seller_encoded"] = df["seller___source"].map(seller_map)

    # Price-derived features
    df["price_to_competitor_ratio"] = df["price_inr"] / (df["competitor_price"] + 1e-9)
    df["discount_amount"] = df["price_inr"] * df["discount_%"] / 100
    df["effective_price"] = df["price_inr"] - df["discount_amount"]

    # Demand elasticity proxy (rolling 7-day)
    df = df.sort_values("date")
    df["units_lag1"] = df["units_sold"].shift(1).fillna(method="bfill")
    df["units_lag7"] = df["units_sold"].shift(7).fillna(method="bfill")
    df["price_lag1"] = df["price_inr"].shift(1).fillna(method="bfill")
    df["rolling_avg_units_7d"] = df["units_sold"].rolling(7, min_periods=1).mean()
    df["rolling_avg_price_7d"] = df["price_inr"].rolling(7, min_periods=1).mean()

    # Revenue
    df["revenue"] = df["effective_price"] * df["units_sold"]

    logger.info(f"Feature engineering done. Shape: {df.shape}")
    return df


# ── 4. Prepare ML sequences ────────────────────────────────────────────────────
FEATURE_COLS = [
    "price_inr", "discount_%", "rating", "competitor_price",
    "day_of_week", "month", "quarter", "is_weekend", "is_festival",
    "is_clearance", "is_in_stock", "seller_encoded",
    "price_to_competitor_ratio", "effective_price",
    "units_lag1", "units_lag7", "price_lag1",
    "rolling_avg_units_7d", "rolling_avg_price_7d",
]
TARGET_COL = "units_sold"


def prepare_sequences(
    df: pd.DataFrame,
    lookback: int = 30,
    forecast_horizon: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (X, y) sequences for LSTM/TFT training."""
    from sklearn.preprocessing import MinMaxScaler

    data = df[FEATURE_COLS + [TARGET_COL]].copy().fillna(0).values
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)

    X, y = [], []
    for i in range(lookback, len(data_scaled) - forecast_horizon + 1):
        X.append(data_scaled[i - lookback:i, :-1])
        y.append(data_scaled[i:i + forecast_horizon, -1])

    return np.array(X), np.array(y), scaler


# ── 5. Ingest to PostgreSQL ────────────────────────────────────────────────────
def ingest_to_db(df: pd.DataFrame) -> int:
    """Upsert cleaned records into pricing_records table."""
    inserted = 0
    with get_db() as db:
        for _, row in df.iterrows():
            record = PricingRecord(
                date=row["date"],
                model_name=row.get("model_name", "iPhone 14"),
                variant=row.get("variant", "256 GB"),
                price=float(row["price_inr"]),
                discount_pct=float(row.get("discount_%", 0)),
                availability=str(row.get("availability", "")),
                rating=float(row.get("rating", 4.5)),
                seller=str(row.get("seller___source", "")),
                customer_reviews=int(row.get("customer_reviews_count", 0)),
                warranty_period=str(row.get("warranty_period", "")),
                price_type=str(row.get("price_type", "")),
                units_sold=float(row.get("units_sold", 0)),
                competitor_price=float(row.get("competitor_price", 0)),
            )
            db.add(record)
            inserted += 1
        logger.info(f"Inserted {inserted} records into DB")
    return inserted


# ── 6. Full pipeline ───────────────────────────────────────────────────────────
def run_ingestion_pipeline(path: Path = DATA_PATH) -> pd.DataFrame:
    """End-to-end: load → clean → engineer → ingest."""
    raw = load_raw_data(path)
    cleaned = clean_data(raw)
    featured = engineer_features(cleaned)
    try:
        ingest_to_db(featured)
    except Exception as e:
        logger.warning(f"DB ingestion skipped (will proceed in-memory): {e}")
    return featured


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = run_ingestion_pipeline()
    print(df[FEATURE_COLS + [TARGET_COL]].describe())
