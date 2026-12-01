"""
Database Seeder — Adaptive Pricing System
Seeds: model_versions table with paper Table I metrics
       pricing_records from CSV dataset
       sample price_predictions for demo mode
Run:   python scripts/seed_db.py
"""

import sys
import logging
from pathlib import Path
from datetime import datetime, timedelta
import random
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Paper Table I — exact metrics from the research paper
PAPER_MODELS = [
    {"version": "LinearRegression-v1.0", "model_type": "Linear Regression",
     "mae": 1240.50, "rmse": 1580.20, "r2_score": 0.52, "mape": 2.15, "is_active": False},
    {"version": "DecisionTree-v1.0",     "model_type": "Decision Tree",
     "mae": 1150.30, "rmse": 1420.10, "r2_score": 0.58, "mape": 1.95, "is_active": False},
    {"version": "RandomForest-v1.0",     "model_type": "Random Forest",
     "mae": 945.20,  "rmse": 1120.45, "r2_score": 0.65, "mape": 1.62, "is_active": False},
    {"version": "LSTM-v1.0",             "model_type": "LSTM",
     "mae": 910.45,  "rmse": 1105.30, "r2_score": 0.68, "mape": 1.10, "is_active": False},
    {"version": "XGBoost-v1.0",          "model_type": "XGBoost",
     "mae": 450.15,  "rmse": 610.20,  "r2_score": 0.81, "mape": 0.85, "is_active": False},
    {"version": "TFT-v1.0",              "model_type": "TFT",
     "mae": 208.06,  "rmse": 312.15,  "r2_score": 0.89, "mape": 0.44, "is_active": True},
]

STRATEGIES   = ["Balanced", "Competitive", "Profit-Max", "Fair Pricing"]
SELLERS      = ["Amazon", "Flipkart", "Apple Store", "Croma", "Reliance Digital"]


def seed_model_versions(db) -> int:
    """Insert all model versions from paper Table I."""
    from backend.db.models import ModelVersion
    inserted = 0
    for m in PAPER_MODELS:
        existing = db.query(ModelVersion).filter_by(version=m["version"]).first()
        if existing:
            continue
        db.add(ModelVersion(
            version=m["version"],
            model_type=m["model_type"],
            mae=m["mae"],
            rmse=m["rmse"],
            r2_score=m["r2_score"],
            mape=m["mape"],
            is_active=m["is_active"],
            training_rows=800,
            trained_at=datetime.utcnow() - timedelta(days=7),
            hyperparams={
                "epochs": 50 if m["model_type"] in ("TFT","LSTM") else None,
                "lookback": 30,
                "source": "paper_table_1",
            },
        ))
        inserted += 1
    db.commit()
    logger.info(f"  ✅ Model versions: {inserted} inserted ({len(PAPER_MODELS)} total)")
    return inserted


def seed_pricing_records(db) -> int:
    """Ingest all CSV records into pricing_records table."""
    try:
        from backend.ml.data_pipeline import run_ingestion_pipeline, DATA_PATH
        df = run_ingestion_pipeline(DATA_PATH)
        logger.info(f"  ✅ Pricing records: {len(df)} ingested from dataset")
        return len(df)
    except Exception as e:
        logger.warning(f"  ⚠️ Pricing records ingestion skipped: {e}")
        return 0


def seed_sample_predictions(db, n: int = 50) -> int:
    """Insert sample price predictions for demo/testing."""
    from backend.db.models import PricePrediction
    rng = random.Random(42)
    inserted = 0
    for i in range(n):
        cur  = rng.uniform(85000, 97000)
        comp = cur * rng.uniform(0.92, 1.08)
        strat= rng.choice(STRATEGIES)
        demand = rng.uniform(2, 12)
        adj    = rng.uniform(-0.04, 0.04)
        sug    = round(cur * (1 + adj), 2)
        sug    = max(cur*0.85, min(cur*1.15, sug))
        db.add(PricePrediction(
            prediction_date=datetime.utcnow() - timedelta(hours=rng.randint(0, 720)),
            input_price=round(cur, 2),
            competitor_price=round(comp, 2),
            strategy=strat,
            predicted_demand=round(demand, 2),
            suggested_price=sug,
            price_floor=round(cur * 0.85, 2),
            price_ceiling=round(cur * 1.15, 2),
            expected_revenue=round(sug * demand, 2),
            fairness_score=round(rng.uniform(0.6, 0.95), 4),
            volatility_score=round(rng.uniform(0.75, 0.99), 4),
            shap_values={
                "Competitor Price":   round((comp - cur) * 0.35, 2),
                "Demand Forecast":    round((demand - 5) * 200 * 0.20, 2),
                "Strategy Selection": round(cur * {"Balanced":0.005,"Competitive":-0.01,
                                                   "Profit-Max":0.025,"Fair Pricing":-0.015}[strat], 2),
                "Stability Constraint": round((sug - cur) * 0.10, 2),
                "Base Price Effect":    round(cur * 0.01, 2),
            },
            model_version="TFT-v1.0",
            session_id=f"seed-session-{i//10}",
        ))
        inserted += 1
    db.commit()
    logger.info(f"  ✅ Sample predictions: {inserted} inserted")
    return inserted


def seed_feedback_records(db, n: int = 20) -> int:
    """Insert feedback loop records linked to predictions."""
    from backend.db.models import FeedbackLoop, PricePrediction
    rng = random.Random(99)
    preds = db.query(PricePrediction).limit(n).all()
    inserted = 0
    for pred in preds:
        actual = pred.predicted_demand * rng.uniform(0.7, 1.3)
        db.add(FeedbackLoop(
            prediction_id=pred.id,
            actual_units_sold=round(actual, 1),
            actual_revenue=round(pred.suggested_price * actual, 2),
            price_applied=pred.suggested_price,
            customer_satisfaction=round(rng.uniform(3.5, 5.0), 1),
            notes="Seeded feedback record",
        ))
        inserted += 1
    db.commit()
    logger.info(f"  ✅ Feedback records: {inserted} inserted")
    return inserted


def run_seeder():
    logger.info("=" * 55)
    logger.info("🌱 Adaptive Pricing DB Seeder")
    logger.info("=" * 55)

    try:
        from backend.db.connection import get_db, init_db
        init_db()
        logger.info("✅ Database tables ready")
    except Exception as e:
        logger.error(f"❌ DB connection failed: {e}")
        logger.info("  Make sure PostgreSQL is running:")
        logger.info("  docker compose up -d postgres")
        sys.exit(1)

    with get_db() as db:
        logger.info("\nSeeding model versions (paper Table I)...")
        seed_model_versions(db)

        logger.info("\nIngesting pricing records from CSV...")
        seed_pricing_records(db)

        logger.info("\nGenerating sample predictions...")
        seed_sample_predictions(db, n=100)

        logger.info("\nGenerating feedback loop records...")
        seed_feedback_records(db, n=30)

    logger.info("\n" + "=" * 55)
    logger.info("✅ Database seeding complete!")
    logger.info("  Connect to DB: psql -h localhost -U pricing_user -d adaptive_pricing")
    logger.info("  Or open pgAdmin: http://localhost:5050")
    logger.info("=" * 55)


if __name__ == "__main__":
    run_seeder()
