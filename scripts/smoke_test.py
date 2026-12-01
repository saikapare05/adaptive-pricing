"""
Smoke Test Script — Post-Deployment Validation
Runs after K8s deployment to verify all services are alive and functional.
Exits with code 1 if any check fails.
"""

import sys
import time
import argparse
import logging
import requests
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

TIMEOUT = 10


def check(name: str, fn) -> bool:
    """Run a check function, log result, return pass/fail."""
    try:
        result, detail = fn()
        if result:
            logger.info(f"  ✅ {name}: {detail}")
        else:
            logger.error(f"  ❌ {name}: {detail}")
        return result
    except Exception as e:
        logger.error(f"  ❌ {name}: Exception — {e}")
        return False


def run_smoke_tests(api_url: str, frontend_url: str, retries: int = 3) -> bool:
    logger.info("=" * 60)
    logger.info(f"🚀 Smoke Tests — {datetime.utcnow().isoformat()}")
    logger.info(f"   API:      {api_url}")
    logger.info(f"   Frontend: {frontend_url}")
    logger.info("=" * 60)

    results = []

    # ── Backend health ─────────────────────────────────────────────────────────
    def test_health():
        for _ in range(retries):
            try:
                r = requests.get(f"{api_url}/health", timeout=TIMEOUT)
                if r.status_code == 200 and r.json().get("status") == "healthy":
                    return True, f"Status=healthy, DB={r.json().get('db')}"
            except:
                time.sleep(5)
        return False, "Health check failed after retries"

    results.append(check("Backend /health", test_health))

    # ── OpenAPI docs ───────────────────────────────────────────────────────────
    def test_docs():
        r = requests.get(f"{api_url}/docs", timeout=TIMEOUT)
        return r.status_code == 200, f"HTTP {r.status_code}"

    results.append(check("Backend /docs (OpenAPI)", test_docs))

    # ── Price recommendation ───────────────────────────────────────────────────
    def test_price_recommend():
        payload = {
            "current_price": 89900.0,
            "competitor_price": 87500.0,
            "strategy": "Balanced",
        }
        r = requests.post(f"{api_url}/api/v1/price/recommend", json=payload, timeout=TIMEOUT)
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}: {r.text[:200]}"
        data = r.json()
        price = data.get("suggested_price", 0)
        if price <= 0:
            return False, f"Invalid suggested_price: {price}"
        return True, f"Suggested price: ₹{price:,.2f}"

    results.append(check("POST /api/v1/price/recommend", test_price_recommend))

    # ── Strategy validation ────────────────────────────────────────────────────
    def test_invalid_strategy():
        r = requests.post(f"{api_url}/api/v1/price/recommend",
                          json={"current_price": 89900, "competitor_price": 87500, "strategy": "INVALID"},
                          timeout=TIMEOUT)
        return r.status_code == 400, f"HTTP {r.status_code} (expected 400)"

    results.append(check("POST /api/v1/price/recommend (invalid strategy → 400)", test_invalid_strategy))

    # ── Demand forecast ────────────────────────────────────────────────────────
    def test_demand_forecast():
        r = requests.get(f"{api_url}/api/v1/forecast/demand?days=7", timeout=TIMEOUT)
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}"
        data = r.json()
        forecasts = data.get("forecasts", [])
        if len(forecasts) != 7:
            return False, f"Expected 7 forecasts, got {len(forecasts)}"
        return True, f"7-day forecast OK, first day demand_q50={forecasts[0].get('demand_q50')}"

    results.append(check("GET /api/v1/forecast/demand", test_demand_forecast))

    # ── Historical data ────────────────────────────────────────────────────────
    def test_historical():
        r = requests.get(f"{api_url}/api/v1/data/historical?limit=10", timeout=TIMEOUT)
        return r.status_code == 200, f"HTTP {r.status_code}"

    results.append(check("GET /api/v1/data/historical", test_historical))

    # ── Model metrics ──────────────────────────────────────────────────────────
    def test_model_metrics():
        r = requests.get(f"{api_url}/api/v1/models/metrics", timeout=TIMEOUT)
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}"
        data = r.json()
        models = [m.get("model", m.get("MODEL", "")) for m in data.get("models", [])]
        if "TFT" not in models:
            return False, f"TFT not found in metrics: {models}"
        tft = next(m for m in data["models"] if m.get("model", m.get("MODEL")) == "TFT")
        mape = tft.get("mape", tft.get("MAPE", 99))
        return True, f"TFT MAPE={mape:.2f}%"

    results.append(check("GET /api/v1/models/metrics (TFT present)", test_model_metrics))

    # ── Analytics summary ──────────────────────────────────────────────────────
    def test_analytics():
        r = requests.get(f"{api_url}/api/v1/analytics/summary", timeout=TIMEOUT)
        return r.status_code == 200, f"HTTP {r.status_code}"

    results.append(check("GET /api/v1/analytics/summary", test_analytics))

    # ── Frontend Streamlit ─────────────────────────────────────────────────────
    def test_frontend():
        try:
            r = requests.get(f"{frontend_url}/_stcore/health", timeout=TIMEOUT)
            return r.status_code == 200, f"HTTP {r.status_code}"
        except Exception as e:
            return False, str(e)

    results.append(check("Frontend Streamlit /_stcore/health", test_frontend))

    # ── Summary ───────────────────────────────────────────────────────────────
    passed = sum(results)
    total  = len(results)
    logger.info("\n" + "=" * 60)
    logger.info(f"SMOKE TEST RESULTS: {passed}/{total} passed")

    if passed == total:
        logger.info("✅ ALL SMOKE TESTS PASSED — deployment is healthy!")
        logger.info("=" * 60)
        return True
    else:
        logger.error(f"❌ {total - passed} SMOKE TEST(S) FAILED")
        logger.info("=" * 60)
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Post-deployment smoke tests")
    parser.add_argument("--api-url",      default="http://localhost:8000")
    parser.add_argument("--frontend-url", default="http://localhost:8501")
    parser.add_argument("--retries",      type=int, default=3)
    args = parser.parse_args()

    ok = run_smoke_tests(args.api_url, args.frontend_url, args.retries)
    sys.exit(0 if ok else 1)
