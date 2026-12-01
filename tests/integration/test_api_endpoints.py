"""
Integration Tests — FastAPI Endpoints
Uses TestClient (no real DB required — mocked)
"""

import sys
import pytest
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi.testclient import TestClient


# ── Mock DB before importing app ──────────────────────────────────────────────
@pytest.fixture(scope="module")
def client():
    with patch("backend.db.connection.init_db"), \
         patch("backend.db.connection.check_connection", return_value=True), \
         patch("backend.ml.data_pipeline.run_ingestion_pipeline") as mock_pipeline:

        import pandas as pd
        # Return a minimal dataframe
        mock_pipeline.return_value = pd.DataFrame({
            "date": pd.date_range("2023-01-01", periods=100),
            "price_inr": np.random.uniform(85000, 95000, 100),
            "units_sold": np.random.randint(1, 15, 100).astype(float),
            "competitor_price": np.random.uniform(84000, 94000, 100),
            "seller___source": ["Amazon"] * 100,
            "price_type": ["Regular Price"] * 100,
            "discount_%": np.zeros(100),
            "rating": np.full(100, 4.5),
        })

        from backend.api.main import app
        with TestClient(app) as c:
            yield c


# ══════════════════════════════════════════════════════════════════════════════
# HEALTH ENDPOINT
# ══════════════════════════════════════════════════════════════════════════════

class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        r = client.get("/health")
        assert r.status_code == 200

    def test_health_has_status_key(self, client):
        r = client.get("/health")
        data = r.json()
        assert "status" in data
        assert data["status"] == "healthy"

    def test_health_has_timestamp(self, client):
        r = client.get("/health")
        assert "timestamp" in r.json()


# ══════════════════════════════════════════════════════════════════════════════
# PRICE RECOMMENDATION ENDPOINT
# ══════════════════════════════════════════════════════════════════════════════

class TestPriceRecommendation:
    VALID_PAYLOAD = {
        "current_price":    89900.0,
        "competitor_price": 87500.0,
        "strategy":         "Balanced",
        "seller":           "Amazon",
        "price_type":       "Regular Price",
    }

    def test_recommend_returns_200(self, client):
        r = client.post("/api/v1/price/recommend", json=self.VALID_PAYLOAD)
        assert r.status_code == 200

    def test_recommend_has_suggested_price(self, client):
        r = client.post("/api/v1/price/recommend", json=self.VALID_PAYLOAD)
        data = r.json()
        assert "suggested_price" in data
        assert data["suggested_price"] > 0

    def test_recommend_price_in_valid_range(self, client):
        r = client.post("/api/v1/price/recommend", json=self.VALID_PAYLOAD)
        data = r.json()
        assert data["suggested_price"] >= data["price_floor"]
        assert data["suggested_price"] <= data["price_ceiling"]

    def test_recommend_has_shap_values(self, client):
        r = client.post("/api/v1/price/recommend", json=self.VALID_PAYLOAD)
        data = r.json()
        assert "shap_values" in data
        assert isinstance(data["shap_values"], dict)

    def test_recommend_has_fairness_score(self, client):
        r = client.post("/api/v1/price/recommend", json=self.VALID_PAYLOAD)
        data = r.json()
        assert "fairness_score" in data
        assert 0.0 <= data["fairness_score"] <= 1.0

    @pytest.mark.parametrize("strategy", ["Competitive", "Profit-Max", "Balanced", "Fair Pricing"])
    def test_all_strategies_accepted(self, client, strategy):
        payload = {**self.VALID_PAYLOAD, "strategy": strategy}
        r = client.post("/api/v1/price/recommend", json=payload)
        assert r.status_code == 200
        assert r.json()["strategy"] == strategy

    def test_invalid_strategy_returns_400(self, client):
        payload = {**self.VALID_PAYLOAD, "strategy": "InvalidStrategy"}
        r = client.post("/api/v1/price/recommend", json=payload)
        assert r.status_code == 400

    def test_zero_price_returns_422(self, client):
        payload = {**self.VALID_PAYLOAD, "current_price": 0}
        r = client.post("/api/v1/price/recommend", json=payload)
        assert r.status_code == 422

    def test_missing_price_returns_422(self, client):
        r = client.post("/api/v1/price/recommend", json={"strategy": "Balanced"})
        assert r.status_code == 422


# ══════════════════════════════════════════════════════════════════════════════
# DEMAND FORECAST ENDPOINT
# ══════════════════════════════════════════════════════════════════════════════

class TestDemandForecast:
    def test_forecast_returns_200(self, client):
        r = client.get("/api/v1/forecast/demand?days=7")
        assert r.status_code == 200

    def test_forecast_returns_correct_length(self, client):
        r = client.get("/api/v1/forecast/demand?days=14")
        data = r.json()
        assert len(data["forecasts"]) == 14

    def test_forecast_has_quantiles(self, client):
        r = client.get("/api/v1/forecast/demand?days=3")
        forecasts = r.json()["forecasts"]
        for fc in forecasts:
            assert "demand_q10" in fc
            assert "demand_q50" in fc
            assert "demand_q90" in fc

    def test_forecast_quantile_ordering(self, client):
        r = client.get("/api/v1/forecast/demand?days=7")
        for fc in r.json()["forecasts"]:
            assert fc["demand_q10"] <= fc["demand_q50"] <= fc["demand_q90"], \
                "Quantiles must be ordered: q10 ≤ q50 ≤ q90"


# ══════════════════════════════════════════════════════════════════════════════
# ANALYTICS ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

class TestAnalyticsEndpoints:
    def test_historical_returns_200(self, client):
        r = client.get("/api/v1/data/historical?limit=30")
        assert r.status_code == 200

    def test_historical_has_records(self, client):
        r = client.get("/api/v1/data/historical?limit=30")
        assert "records" in r.json()

    def test_summary_returns_200(self, client):
        r = client.get("/api/v1/analytics/summary")
        assert r.status_code == 200

    def test_summary_has_price_stats(self, client):
        r = client.get("/api/v1/analytics/summary")
        data = r.json()
        if "price_stats" in data:
            assert "min" in data["price_stats"]
            assert "max" in data["price_stats"]
            assert "mean" in data["price_stats"]

    def test_model_metrics_returns_200(self, client):
        r = client.get("/api/v1/models/metrics")
        assert r.status_code == 200

    def test_model_metrics_has_tft(self, client):
        r = client.get("/api/v1/models/metrics")
        models = [m.get("model", m.get("MODEL", "")) for m in r.json().get("models", [])]
        assert "TFT" in models, "TFT should be in model metrics"

    def test_strategies_endpoint(self, client):
        r = client.get("/api/v1/strategies")
        assert r.status_code == 200
        strategies = [s["name"] for s in r.json()["strategies"]]
        assert "Balanced" in strategies
        assert "Competitive" in strategies


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
