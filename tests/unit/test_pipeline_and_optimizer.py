"""
Unit Tests — Adaptive Pricing System
Tests: data pipeline, optimizer, model utilities
"""

import sys
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent))


# ══════════════════════════════════════════════════════════════════════════════
# DATA PIPELINE TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestDataPipeline:
    """Tests for data loading, cleaning, and feature engineering."""

    @pytest.fixture
    def sample_raw_df(self):
        return pd.DataFrame({
            "Date":                   ["9/16/2022", "9/17/2022", "9/18/2022", "9/19/2022", "9/20/2022"],
            "Model Name":             ["iPhone 14"] * 5,
            "Variant":                ["256 GB"] * 5,
            "Price (₹)":              [89380.0, 91987.0, 92918.0, 92626.0, 88000.0],
            "Discount (%)":           [10.53, 7.92, 6.99, 7.28, 5.0],
            "Availability":           ["In Stock"] * 4 + ["Out of Stock"],
            "Rating":                 [4.72, 4.43, 4.66, 4.72, None],
            "Seller / Source":        ["Croma", "Croma", "Apple Store", "Reliance Digital", "Amazon"],
            "Customer Reviews Count": [15, 32, 54, 80, 20],
            "Warranty Period":        ["1 Year Apple Warranty"] * 5,
            "Price Type":             ["Festival Offer"] * 3 + ["Regular Price"] * 2,
            "Units Sold":             [3.0, 4.0, 2.0, 3.0, None],
            "Competitor_Price":       [None] * 5,
            "Units_Sold":             [None] * 5,
            "Model_Version":          [None] * 5,
            "Adaptive_Price":         [None] * 5,
        })

    def test_clean_data_parses_dates(self, sample_raw_df):
        from backend.ml.data_pipeline import clean_data
        cleaned = clean_data(sample_raw_df)
        assert pd.api.types.is_datetime64_any_dtype(cleaned["date"]), "date column should be datetime"

    def test_clean_data_no_null_price(self, sample_raw_df):
        from backend.ml.data_pipeline import clean_data
        cleaned = clean_data(sample_raw_df)
        assert cleaned["price_inr"].isna().sum() == 0, "No null prices after cleaning"

    def test_clean_data_rating_filled(self, sample_raw_df):
        from backend.ml.data_pipeline import clean_data
        cleaned = clean_data(sample_raw_df)
        assert cleaned["rating"].isna().sum() == 0, "Ratings should be filled"

    def test_clean_data_units_sold_filled(self, sample_raw_df):
        from backend.ml.data_pipeline import clean_data
        cleaned = clean_data(sample_raw_df)
        assert cleaned["units_sold"].isna().sum() == 0, "Units sold should be filled"

    def test_clean_data_competitor_price_simulated(self, sample_raw_df):
        from backend.ml.data_pipeline import clean_data
        cleaned = clean_data(sample_raw_df)
        assert "competitor_price" in cleaned.columns
        assert cleaned["competitor_price"].isna().sum() == 0

    def test_engineer_features_adds_time_cols(self, sample_raw_df):
        from backend.ml.data_pipeline import clean_data, engineer_features
        cleaned = clean_data(sample_raw_df)
        featured = engineer_features(cleaned)
        for col in ["day_of_week", "month", "quarter", "is_weekend", "is_festival"]:
            assert col in featured.columns, f"Missing feature: {col}"

    def test_engineer_features_price_ratio(self, sample_raw_df):
        from backend.ml.data_pipeline import clean_data, engineer_features
        cleaned = clean_data(sample_raw_df)
        featured = engineer_features(cleaned)
        assert "price_to_competitor_ratio" in featured.columns
        assert (featured["price_to_competitor_ratio"] > 0).all()

    def test_prepare_sequences_shape(self, sample_raw_df):
        """Test sequence shapes for ML training."""
        from backend.ml.data_pipeline import clean_data, engineer_features, prepare_sequences, FEATURE_COLS
        # Need at least lookback+2 rows
        df = pd.concat([sample_raw_df] * 10, ignore_index=True)
        cleaned = clean_data(df)
        featured = engineer_features(cleaned)
        X, y, scaler = prepare_sequences(featured, lookback=5)
        assert X.ndim == 3, "X should be 3D (samples, timesteps, features)"
        assert X.shape[1] == 5, "Timesteps should equal lookback"
        assert X.shape[2] == len(FEATURE_COLS), "Features dimension mismatch"
        assert len(X) == len(y), "X and y must have same length"


# ══════════════════════════════════════════════════════════════════════════════
# OPTIMIZER TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestPricingOptimizer:
    """Tests for the multi-objective pricing optimizer."""

    @pytest.fixture
    def base_ctx(self):
        from backend.ml.optimizer import PricingContext
        return PricingContext(
            current_price=89900.0,
            competitor_price=87500.0,
            predicted_demand=5.0,
            strategy="Balanced",
            price_floor=80000.0,
            price_ceiling=100000.0,
        )

    def test_optimize_returns_decision(self, base_ctx):
        from backend.ml.optimizer import AdaptivePricingOptimizer
        opt = AdaptivePricingOptimizer()
        decision = opt.optimize(base_ctx)
        assert decision is not None
        assert decision.suggested_price > 0

    def test_optimize_respects_floor(self, base_ctx):
        from backend.ml.optimizer import AdaptivePricingOptimizer
        opt = AdaptivePricingOptimizer()
        decision = opt.optimize(base_ctx)
        assert decision.suggested_price >= base_ctx.price_floor, "Price must not go below floor"

    def test_optimize_respects_ceiling(self, base_ctx):
        from backend.ml.optimizer import AdaptivePricingOptimizer
        opt = AdaptivePricingOptimizer()
        decision = opt.optimize(base_ctx)
        assert decision.suggested_price <= base_ctx.price_ceiling, "Price must not exceed ceiling"

    def test_optimize_daily_change_cap(self, base_ctx):
        from backend.ml.optimizer import AdaptivePricingOptimizer
        opt = AdaptivePricingOptimizer()
        decision = opt.optimize(base_ctx)
        max_change = base_ctx.current_price * base_ctx.max_daily_change_pct
        assert abs(decision.suggested_price - base_ctx.current_price) <= max_change + 1.0

    def test_fairness_score_range(self, base_ctx):
        from backend.ml.optimizer import AdaptivePricingOptimizer
        opt = AdaptivePricingOptimizer()
        decision = opt.optimize(base_ctx)
        assert 0.0 <= decision.fairness_score <= 1.0, "Fairness score must be 0–1"

    def test_shap_values_present(self, base_ctx):
        from backend.ml.optimizer import AdaptivePricingOptimizer
        opt = AdaptivePricingOptimizer()
        decision = opt.optimize(base_ctx)
        assert isinstance(decision.shap_values, dict)
        assert len(decision.shap_values) > 0

    @pytest.mark.parametrize("strategy", ["Competitive", "Profit-Max", "Balanced", "Fair Pricing"])
    def test_all_strategies_valid(self, strategy):
        from backend.ml.optimizer import AdaptivePricingOptimizer, PricingContext
        opt = AdaptivePricingOptimizer()
        ctx = PricingContext(
            current_price=89900.0,
            competitor_price=87500.0,
            predicted_demand=5.0,
            strategy=strategy,
        )
        decision = opt.optimize(ctx)
        assert decision.suggested_price > 0
        assert decision.strategy == strategy

    def test_high_competitor_price_pushes_up(self):
        """When competitor is much higher, Profit-Max should suggest higher price."""
        from backend.ml.optimizer import AdaptivePricingOptimizer, PricingContext
        opt = AdaptivePricingOptimizer()
        ctx_low  = PricingContext(89900, 87000, 5.0, "Profit-Max")
        ctx_high = PricingContext(89900, 99000, 5.0, "Profit-Max")
        d_low  = opt.optimize(ctx_low)
        d_high = opt.optimize(ctx_high)
        assert d_high.suggested_price >= d_low.suggested_price, \
            "Higher competitor price should not result in lower suggestion for Profit-Max"

    def test_demand_response_function(self):
        from backend.ml.optimizer import demand_response
        # Price increase → demand decrease
        base = demand_response(10.0, 90000, 90000)   # no change
        higher = demand_response(10.0, 90000, 95000) # price up 5.5%
        assert base == pytest.approx(10.0, rel=1e-3)
        assert higher < base, "Higher price should reduce demand"


# ══════════════════════════════════════════════════════════════════════════════
# API SCHEMA TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestApiSchemas:
    """Tests for Pydantic request/response validation."""

    def test_pricing_request_valid(self):
        from backend.api.main import PricingRequest
        req = PricingRequest(
            current_price=89900.0,
            competitor_price=87500.0,
            strategy="Balanced",
        )
        assert req.current_price == 89900.0
        assert req.strategy == "Balanced"

    def test_pricing_request_rejects_zero_price(self):
        from backend.api.main import PricingRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            PricingRequest(current_price=0, competitor_price=87500.0)

    def test_pricing_request_rejects_negative_price(self):
        from backend.api.main import PricingRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            PricingRequest(current_price=-100, competitor_price=87500.0)


# ══════════════════════════════════════════════════════════════════════════════
# ML MODEL TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestMLModels:
    """Tests for TFT and LSTM model construction."""

    def test_build_tft_model(self):
        from backend.ml.models import build_tft_model
        model = build_tft_model(lookback=10, n_features=5, units=16, n_heads=2)
        assert model is not None
        assert model.name == "TFT"

    def test_build_lstm_model(self):
        from backend.ml.models import build_lstm_model
        model = build_lstm_model(lookback=10, n_features=5, units=16)
        assert model is not None
        assert model.name == "LSTM_Baseline"

    def test_tft_output_shape(self):
        from backend.ml.models import build_tft_model
        import numpy as np
        model = build_tft_model(lookback=10, n_features=5, units=16, n_heads=2)
        X = np.random.rand(4, 10, 5).astype(np.float32)
        y = model.predict(X, verbose=0)
        assert y.shape == (4, 3), f"Expected (4,3) for 3 quantiles, got {y.shape}"

    def test_lstm_output_shape(self):
        from backend.ml.models import build_lstm_model
        import numpy as np
        model = build_lstm_model(lookback=10, n_features=5, units=16)
        X = np.random.rand(4, 10, 5).astype(np.float32)
        y = model.predict(X, verbose=0)
        assert y.shape == (4, 1), f"Expected (4,1), got {y.shape}"

    def test_quantile_loss_shape(self):
        from backend.ml.models import quantile_loss
        import tensorflow as tf
        loss_fn = quantile_loss([0.1, 0.5, 0.9])
        y_true = tf.constant([[1.0], [2.0], [3.0]])
        y_pred = tf.constant([[1.0, 1.2, 1.5], [1.8, 2.1, 2.4], [2.8, 3.0, 3.3]])
        loss = loss_fn(y_true, y_pred)
        assert loss.numpy() >= 0, "Loss must be non-negative"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
