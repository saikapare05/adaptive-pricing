"""
Prometheus Metrics — Custom Business Metrics
"""
import time, logging
logger = logging.getLogger(__name__)

try:
    from prometheus_client import Counter, Histogram, Gauge
    PROMETHEUS_AVAILABLE = True

    http_requests_total = Counter("http_requests_total", "Total HTTP requests", ["method", "endpoint", "status"])
    http_request_duration_seconds = Histogram("http_request_duration_seconds", "HTTP request duration", ["method", "endpoint"])
    pricing_recommendations_total = Counter("pricing_recommendations_total", "Total recommendations", ["strategy"])
    pricing_suggested_price = Gauge("pricing_suggested_price_rupees", "Suggested price INR", ["strategy"])
    pricing_fairness_score = Gauge("pricing_fairness_score", "Fairness score 0-1")
    pricing_predicted_demand = Gauge("pricing_predicted_demand_units", "Predicted demand units", ["strategy"])
    pricing_expected_revenue = Gauge("pricing_expected_revenue_rupees", "Expected revenue INR", ["strategy"])
    ml_model_mape = Gauge("ml_model_mape_percent", "Model MAPE %", ["model_name"])
    ml_model_r2 = Gauge("ml_model_r2_score", "Model R2", ["model_name"])

    # Seed paper metrics
    for _m, _v in {"TFT":(0.44,0.89),"XGBoost":(0.85,0.81),"LSTM":(1.10,0.68)}.items():
        ml_model_mape.labels(model_name=_m).set(_v[0])
        ml_model_r2.labels(model_name=_m).set(_v[1])

    logger.info("Prometheus metrics initialized")
except ImportError:
    PROMETHEUS_AVAILABLE = False


def record_pricing_decision(d: dict):
    if not PROMETHEUS_AVAILABLE: return
    try:
        s = d.get("strategy","unknown")
        pricing_recommendations_total.labels(strategy=s).inc()
        pricing_suggested_price.labels(strategy=s).set(d.get("suggested_price",0))
        pricing_fairness_score.set(d.get("fairness_score",0))
        pricing_predicted_demand.labels(strategy=s).set(d.get("predicted_demand",0))
        pricing_expected_revenue.labels(strategy=s).set(d.get("expected_revenue",0))
    except Exception as e:
        logger.warning(f"Metrics error: {e}")

def update_model_metrics(name, mae, rmse, r2, mape):
    if not PROMETHEUS_AVAILABLE: return
    ml_model_mape.labels(model_name=name).set(mape)
    ml_model_r2.labels(model_name=name).set(r2)
