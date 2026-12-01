"""
Utility modules — Adaptive Pricing System
Logging setup · Prometheus metrics · Redis cache · Helper functions
"""

import os
import time
import logging
import functools
import json
from typing import Any, Optional, Callable
from datetime import datetime, timedelta


# ══════════════════════════════════════════════════════════════════════════════
# STRUCTURED LOGGING
# ══════════════════════════════════════════════════════════════════════════════

def setup_logging(name: str = "adaptive_pricing", level: str = None) -> logging.Logger:
    """Configure structured logging with consistent format."""
    log_level = getattr(logging, (level or os.getenv("LOG_LEVEL", "INFO")).upper())

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handler = logging.StreamHandler()
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    if not logger.handlers:
        logger.addHandler(handler)

    return logger


logger = setup_logging()


# ══════════════════════════════════════════════════════════════════════════════
# PROMETHEUS METRICS
# ══════════════════════════════════════════════════════════════════════════════

try:
    from prometheus_client import Counter, Histogram, Gauge, Summary

    # Request counters
    PRICE_RECOMMENDATIONS = Counter(
        "pricing_recommendations_total",
        "Total price recommendations generated",
        ["strategy", "model_version"],
    )
    PREDICTION_ERRORS = Counter(
        "pricing_prediction_errors_total",
        "Total prediction errors",
        ["error_type"],
    )

    # Latency histograms
    PREDICTION_LATENCY = Histogram(
        "pricing_prediction_duration_seconds",
        "Time taken to generate a price recommendation",
        buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
    )
    DB_QUERY_LATENCY = Histogram(
        "db_query_duration_seconds",
        "Time taken for database queries",
        ["operation"],
    )

    # Business metrics gauges
    CURRENT_SUGGESTED_PRICE = Gauge(
        "pricing_current_suggested_price_inr",
        "Most recently suggested price",
    )
    FAIRNESS_SCORE = Gauge(
        "pricing_fairness_score",
        "Most recent fairness score (0–1)",
    )
    MODEL_MAPE = Gauge(
        "ml_model_mape_percent",
        "Current active model MAPE percentage",
        ["model_name"],
    )

    # Seed known model MAPEs from paper
    MODEL_MAPE.labels(model_name="TFT").set(0.44)
    MODEL_MAPE.labels(model_name="LSTM").set(1.10)
    MODEL_MAPE.labels(model_name="XGBoost").set(0.85)

    PROMETHEUS_AVAILABLE = True
    logger.info("✅ Prometheus metrics initialized")

except ImportError:
    PROMETHEUS_AVAILABLE = False
    logger.warning("prometheus_client not installed — metrics disabled")

    # Stub classes so code doesn't break
    class _Stub:
        def labels(self, **k): return self
        def inc(self, *a, **k): pass
        def observe(self, *a, **k): pass
        def set(self, *a, **k): pass
        def time(self): return _StubCtx()

    class _StubCtx:
        def __enter__(self): return self
        def __exit__(self, *a): pass

    _s = _Stub()
    PRICE_RECOMMENDATIONS = PREDICTION_ERRORS = PREDICTION_LATENCY = \
        DB_QUERY_LATENCY = CURRENT_SUGGESTED_PRICE = FAIRNESS_SCORE = MODEL_MAPE = _s


def track_recommendation(strategy: str, model_version: str = "TFT-v1.0"):
    """Increment recommendation counter."""
    PRICE_RECOMMENDATIONS.labels(strategy=strategy, model_version=model_version).inc()


def track_prediction_time(fn: Callable) -> Callable:
    """Decorator: measure prediction latency."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with PREDICTION_LATENCY.time():
            return fn(*args, **kwargs)
    return wrapper


# ══════════════════════════════════════════════════════════════════════════════
# REDIS CACHE
# ══════════════════════════════════════════════════════════════════════════════

class PricingCache:
    """Redis-backed cache for predictions and model outputs."""

    DEFAULT_TTL = 300  # 5 minutes

    def __init__(self):
        self._client = None
        self._enabled = False
        self._connect()

    def _connect(self):
        try:
            import redis
            url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
            self._client = redis.from_url(url, decode_responses=True, socket_timeout=2)
            self._client.ping()
            self._enabled = True
            logger.info("✅ Redis cache connected")
        except Exception as e:
            logger.warning(f"Redis unavailable — caching disabled: {e}")
            self._enabled = False

    def get(self, key: str) -> Optional[Any]:
        if not self._enabled:
            return None
        try:
            val = self._client.get(f"pricing:{key}")
            return json.loads(val) if val else None
        except Exception:
            return None

    def set(self, key: str, value: Any, ttl: int = DEFAULT_TTL) -> bool:
        if not self._enabled:
            return False
        try:
            self._client.setex(f"pricing:{key}", ttl, json.dumps(value, default=str))
            return True
        except Exception:
            return False

    def delete(self, key: str) -> bool:
        if not self._enabled:
            return False
        try:
            self._client.delete(f"pricing:{key}")
            return True
        except Exception:
            return False

    def cached(self, ttl: int = DEFAULT_TTL):
        """Decorator: cache function result by args."""
        def decorator(fn: Callable) -> Callable:
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                cache_key = f"{fn.__name__}:{hash(str(args) + str(sorted(kwargs.items())))}"
                cached_val = self.get(cache_key)
                if cached_val is not None:
                    logger.debug(f"Cache HIT: {cache_key}")
                    return cached_val
                result = fn(*args, **kwargs)
                self.set(cache_key, result, ttl)
                return result
            return wrapper
        return decorator

    @property
    def is_available(self) -> bool:
        return self._enabled


# Singleton
cache = PricingCache()


# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def format_inr(value: float) -> str:
    """Format number as Indian Rupee string."""
    return f"₹{value:,.2f}"


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp value between lo and hi."""
    return max(lo, min(hi, value))


def pct_change(old: float, new: float) -> float:
    """Calculate percentage change from old to new."""
    if old == 0:
        return 0.0
    return (new - old) / old * 100


def is_festival_season(date: datetime) -> bool:
    """Heuristic: detect Indian festival/sale seasons."""
    month, day = date.month, date.day
    # Diwali (Oct–Nov), Republic Day (Jan 26), Dussehra (Oct), Christmas (Dec)
    return any([
        month == 10,
        month == 11 and day <= 20,
        month == 12 and day >= 20,
        month == 1  and 24 <= day <= 28,
    ])


def rolling_volatility(prices: list, window: int = 7) -> float:
    """Compute rolling price volatility (std / mean) over last `window` days."""
    if len(prices) < 2:
        return 0.0
    recent = prices[-window:]
    mean   = sum(recent) / len(recent)
    if mean == 0:
        return 0.0
    variance = sum((p - mean) ** 2 for p in recent) / len(recent)
    return (variance ** 0.5) / mean


def timer(fn: Callable) -> Callable:
    """Simple timing decorator — logs execution time."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.debug(f"{fn.__name__} took {elapsed*1000:.1f}ms")
        return result
    return wrapper


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safe division — returns `default` when denominator is zero."""
    if denominator == 0:
        return default
    return numerator / denominator
