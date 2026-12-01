"""
PostgreSQL Database Models using SQLAlchemy ORM
Adaptive Pricing System - iPhone 14 E-Commerce
"""

from sqlalchemy import (
    Column, Integer, Float, String, DateTime, Boolean,
    Text, ForeignKey, Index, create_engine
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship, sessionmaker
from sqlalchemy.dialects.postgresql import JSONB
from datetime import datetime

Base = declarative_base()


class PricingRecord(Base):
    """Raw daily pricing records from CSV dataset."""
    __tablename__ = "pricing_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(DateTime, nullable=False, index=True)
    model_name = Column(String(100), default="iPhone 14")
    variant = Column(String(50), default="256 GB")
    price = Column(Float, nullable=False)
    discount_pct = Column(Float, default=0.0)
    availability = Column(String(50))
    rating = Column(Float)
    seller = Column(String(100))
    customer_reviews = Column(Integer)
    warranty_period = Column(String(100))
    price_type = Column(String(50))
    units_sold = Column(Float)
    competitor_price = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("idx_pricing_date_seller", "date", "seller"),
    )

    def to_dict(self):
        return {
            "id": self.id,
            "date": self.date.isoformat() if self.date else None,
            "model_name": self.model_name,
            "variant": self.variant,
            "price": self.price,
            "discount_pct": self.discount_pct,
            "availability": self.availability,
            "rating": self.rating,
            "seller": self.seller,
            "customer_reviews": self.customer_reviews,
            "price_type": self.price_type,
            "units_sold": self.units_sold,
            "competitor_price": self.competitor_price,
        }


class ModelVersion(Base):
    """ML model version registry."""
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    version = Column(String(50), unique=True, nullable=False)
    model_type = Column(String(50))          # TFT, LSTM, XGBoost, etc.
    mae = Column(Float)
    rmse = Column(Float)
    r2_score = Column(Float)
    mape = Column(Float)
    training_rows = Column(Integer)
    hyperparams = Column(JSONB)
    is_active = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    trained_at = Column(DateTime)

    predictions = relationship("PricePrediction", back_populates="model_version_rel")

    def to_dict(self):
        return {
            "version": self.version,
            "model_type": self.model_type,
            "mae": self.mae,
            "rmse": self.rmse,
            "r2_score": self.r2_score,
            "mape": self.mape,
            "is_active": self.is_active,
            "trained_at": self.trained_at.isoformat() if self.trained_at else None,
        }


class PricePrediction(Base):
    """Every price recommendation the system generates."""
    __tablename__ = "price_predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    prediction_date = Column(DateTime, default=datetime.utcnow, index=True)
    input_price = Column(Float, nullable=False)
    competitor_price = Column(Float)
    strategy = Column(String(50))            # Competitive, Profit-Max, Balanced
    predicted_demand = Column(Float)
    suggested_price = Column(Float, nullable=False)
    price_floor = Column(Float)
    price_ceiling = Column(Float)
    expected_revenue = Column(Float)
    fairness_score = Column(Float)
    volatility_score = Column(Float)
    shap_values = Column(JSONB)
    model_version = Column(String(50), ForeignKey("model_versions.version"))
    session_id = Column(String(100))
    created_at = Column(DateTime, default=datetime.utcnow)

    model_version_rel = relationship("ModelVersion", back_populates="predictions")

    def to_dict(self):
        return {
            "id": self.id,
            "prediction_date": self.prediction_date.isoformat(),
            "input_price": self.input_price,
            "competitor_price": self.competitor_price,
            "strategy": self.strategy,
            "predicted_demand": self.predicted_demand,
            "suggested_price": self.suggested_price,
            "expected_revenue": self.expected_revenue,
            "fairness_score": self.fairness_score,
            "model_version": self.model_version,
        }


class FeedbackLoop(Base):
    """Actual vs predicted outcomes for continuous learning."""
    __tablename__ = "feedback_loop"

    id = Column(Integer, primary_key=True, autoincrement=True)
    prediction_id = Column(Integer, ForeignKey("price_predictions.id"))
    actual_units_sold = Column(Float)
    actual_revenue = Column(Float)
    price_applied = Column(Float)
    customer_satisfaction = Column(Float)
    feedback_date = Column(DateTime, default=datetime.utcnow)
    notes = Column(Text)

    def to_dict(self):
        return {
            "id": self.id,
            "prediction_id": self.prediction_id,
            "actual_units_sold": self.actual_units_sold,
            "actual_revenue": self.actual_revenue,
            "price_applied": self.price_applied,
            "feedback_date": self.feedback_date.isoformat(),
        }


class DemandForecast(Base):
    """Multi-horizon demand forecasts."""
    __tablename__ = "demand_forecasts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    forecast_date = Column(DateTime, default=datetime.utcnow)
    horizon_days = Column(Integer)           # 1, 7, 14, 30
    forecasted_demand_q10 = Column(Float)
    forecasted_demand_q50 = Column(Float)
    forecasted_demand_q90 = Column(Float)
    input_features = Column(JSONB)
    model_version = Column(String(50))
    created_at = Column(DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "forecast_date": self.forecast_date.isoformat(),
            "horizon_days": self.horizon_days,
            "demand_q10": self.forecasted_demand_q10,
            "demand_q50": self.forecasted_demand_q50,
            "demand_q90": self.forecasted_demand_q90,
        }
