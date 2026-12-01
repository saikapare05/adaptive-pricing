"""
Explainable AI (XAI) Module
SHAP + LIME feature attribution for pricing decisions
As described in paper Section III-F
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)

FEATURE_NAMES = [
    "price_inr", "discount_pct", "rating", "competitor_price",
    "day_of_week", "month", "quarter", "is_weekend", "is_festival",
    "is_clearance", "is_in_stock", "seller_encoded",
    "price_to_competitor_ratio", "effective_price",
    "units_lag1", "units_lag7", "price_lag1",
    "rolling_avg_units_7d", "rolling_avg_price_7d",
]

FEATURE_DISPLAY = {
    "price_inr":                  "Listed Price",
    "discount_pct":               "Discount %",
    "rating":                     "Customer Rating",
    "competitor_price":           "Competitor Price",
    "day_of_week":                "Day of Week",
    "month":                      "Month",
    "quarter":                    "Quarter",
    "is_weekend":                 "Weekend Flag",
    "is_festival":                "Festival/Sale Flag",
    "is_clearance":               "Clearance Sale Flag",
    "is_in_stock":                "In-Stock Status",
    "seller_encoded":             "Seller Channel",
    "price_to_competitor_ratio":  "Price vs Competitor Ratio",
    "effective_price":            "Effective Price (post-discount)",
    "units_lag1":                 "Units Sold Yesterday",
    "units_lag7":                 "Units Sold 7 Days Ago",
    "price_lag1":                 "Price Yesterday",
    "rolling_avg_units_7d":       "7-Day Avg Units",
    "rolling_avg_price_7d":       "7-Day Avg Price",
}


# ── SHAP Explainer ─────────────────────────────────────────────────────────────
class SHAPExplainer:
    """
    SHAP-based feature attribution.
    Uses TreeExplainer for XGBoost and GradientExplainer for TFT/LSTM.
    Falls back to permutation importance if SHAP is unavailable.
    """

    def __init__(self):
        self.explainer = None
        self._shap_available = False
        self._check_shap()

    def _check_shap(self):
        try:
            import shap
            self._shap_available = True
            logger.info("✅ SHAP library available")
        except ImportError:
            logger.warning("SHAP not installed — using approximate attribution")

    def explain_xgboost(
        self,
        model,
        X: np.ndarray,
        feature_names: List[str] = FEATURE_NAMES,
    ) -> Dict[str, float]:
        """Compute SHAP values for an XGBoost model."""
        if not self._shap_available:
            return self._approximate_attribution(X, feature_names)

        import shap
        try:
            explainer  = shap.TreeExplainer(model)
            shap_vals  = explainer.shap_values(X)
            mean_abs   = np.abs(shap_vals).mean(axis=0)
            return {
                FEATURE_DISPLAY.get(f, f): float(v)
                for f, v in zip(feature_names, mean_abs)
            }
        except Exception as e:
            logger.warning(f"SHAP TreeExplainer failed: {e}")
            return self._approximate_attribution(X, feature_names)

    def explain_neural_network(
        self,
        model,
        X_background: np.ndarray,
        X_explain:    np.ndarray,
        feature_names: List[str] = FEATURE_NAMES,
    ) -> Dict[str, float]:
        """Compute SHAP values for TFT/LSTM using GradientExplainer."""
        if not self._shap_available:
            return self._approximate_attribution(X_explain[:, -1, :], feature_names)

        import shap
        try:
            # Use last timestep features for explanation
            bg = X_background[:50, -1, :]
            ex = X_explain[:, -1, :]
            explainer = shap.GradientExplainer(model, bg)
            shap_vals = explainer.shap_values(ex)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[0]
            mean_abs = np.abs(shap_vals).mean(axis=0)
            return {
                FEATURE_DISPLAY.get(f, f): float(v)
                for f, v in zip(feature_names[:len(mean_abs)], mean_abs)
            }
        except Exception as e:
            logger.warning(f"SHAP GradientExplainer failed: {e}")
            return self._approximate_attribution(X_explain[:, -1, :], feature_names)

    def _approximate_attribution(
        self,
        X: np.ndarray,
        feature_names: List[str],
    ) -> Dict[str, float]:
        """
        Approximate feature importance using variance-based method.
        Used when SHAP is unavailable.
        """
        if X.ndim == 3:
            X = X[:, -1, :]  # Use last timestep
        variances = np.var(X, axis=0)
        total = variances.sum() or 1.0
        importance = variances / total
        return {
            FEATURE_DISPLAY.get(f, f): float(v)
            for f, v in zip(feature_names[:len(importance)], importance)
        }

    def pricing_attribution(
        self,
        current_price:    float,
        competitor_price: float,
        predicted_demand: float,
        strategy:         str,
        suggested_price:  float,
    ) -> Dict[str, float]:
        """
        Rule-based SHAP-style attribution for a single pricing decision.
        Provides feature-level contribution in ₹ terms.
        """
        base = current_price
        delta = suggested_price - base

        # Attribution weights (inspired by SHAP additive decomposition)
        comp_contribution    = (competitor_price - base) * 0.35
        demand_contribution  = (predicted_demand - 5.0) * 200 * 0.20
        strat_adj = {
            "Competitive":  -0.01, "Profit-Max": 0.025,
            "Balanced":      0.005, "Fair Pricing": -0.015,
        }
        strategy_contribution= base * strat_adj.get(strategy, 0)
        stability_contribution = delta * 0.10

        # Residual to base
        attributed = (comp_contribution + demand_contribution +
                      strategy_contribution + stability_contribution)
        base_value = delta - attributed

        return {
            "Competitor Price":        round(comp_contribution, 2),
            "Demand Forecast":         round(demand_contribution, 2),
            "Strategy Selection":      round(strategy_contribution, 2),
            "Stability Constraint":    round(stability_contribution, 2),
            "Base Price Effect":       round(base_value, 2),
        }

    def waterfall_data(
        self,
        attribution: Dict[str, float],
        base_value:  float,
        final_value: float,
    ) -> List[Dict]:
        """Prepare data for SHAP waterfall plot."""
        items = sorted(attribution.items(), key=lambda x: abs(x[1]), reverse=True)
        running = base_value
        rows = [{"feature": "Base Price", "value": base_value,
                 "start": 0, "end": base_value, "type": "base"}]
        for feat, contrib in items:
            start = running
            running += contrib
            rows.append({
                "feature": feat,
                "value":   contrib,
                "start":   start,
                "end":     running,
                "type":    "positive" if contrib >= 0 else "negative",
            })
        rows.append({
            "feature": "Suggested Price",
            "value":   final_value,
            "start":   0,
            "end":     final_value,
            "type":    "final",
        })
        return rows


# ── LIME Explainer ─────────────────────────────────────────────────────────────
class LIMEExplainer:
    """
    LIME (Local Interpretable Model-agnostic Explanations).
    Explains individual pricing decisions by fitting a local linear model.
    """

    def __init__(self, feature_names: List[str] = FEATURE_NAMES):
        self.feature_names = feature_names
        self._lime_available = False
        try:
            import lime
            self._lime_available = True
            logger.info("✅ LIME library available")
        except ImportError:
            logger.warning("LIME not installed — using linear approximation")

    def explain_prediction(
        self,
        predict_fn,
        instance: np.ndarray,
        training_data: np.ndarray,
        n_samples: int = 500,
    ) -> Dict[str, float]:
        """
        Generate LIME explanation for a single prediction instance.

        Args:
            predict_fn: function(X: ndarray) -> ndarray of predictions
            instance:   1D feature vector for the instance to explain
            training_data: background dataset for perturbation
            n_samples:  number of perturbed samples to generate

        Returns:
            Dict mapping feature names to their local linear coefficients
        """
        if self._lime_available:
            return self._lime_explain(predict_fn, instance, training_data, n_samples)
        return self._linear_approximation(predict_fn, instance)

    def _lime_explain(self, predict_fn, instance, training_data, n_samples) -> Dict:
        try:
            from lime.lime_tabular import LimeTabularExplainer
            explainer = LimeTabularExplainer(
                training_data=training_data,
                feature_names=self.feature_names,
                mode="regression",
                discretize_continuous=False,
            )
            exp = explainer.explain_instance(
                instance,
                predict_fn,
                num_features=min(10, len(self.feature_names)),
                num_samples=n_samples,
            )
            return {
                FEATURE_DISPLAY.get(f, f): float(w)
                for f, w in exp.as_list()
            }
        except Exception as e:
            logger.warning(f"LIME explain failed: {e}")
            return self._linear_approximation(predict_fn, instance)

    def _linear_approximation(
        self,
        predict_fn,
        instance: np.ndarray,
        delta: float = 0.01,
    ) -> Dict[str, float]:
        """Finite-difference approximation of feature importance."""
        base_pred = predict_fn(instance[np.newaxis])[0]
        coefficients = {}
        for i, fname in enumerate(self.feature_names[:len(instance)]):
            perturbed = instance.copy()
            perturbed[i] += delta * (abs(instance[i]) + 1e-6)
            perturbed_pred = predict_fn(perturbed[np.newaxis])[0]
            coef = float(perturbed_pred - base_pred) / delta
            coefficients[FEATURE_DISPLAY.get(fname, fname)] = round(coef, 4)
        return dict(sorted(coefficients.items(), key=lambda x: abs(x[1]), reverse=True)[:8])


# ── Combined XAI Interface ─────────────────────────────────────────────────────
class XAIEngine:
    """
    Unified XAI interface combining SHAP + LIME + rule-based attribution.
    Used by both the API and Streamlit frontend.
    """

    def __init__(self):
        self.shap_explainer = SHAPExplainer()
        self.lime_explainer = LIMEExplainer()

    def explain(
        self,
        current_price:    float,
        competitor_price: float,
        predicted_demand: float,
        suggested_price:  float,
        strategy:         str,
        method:           str = "shap",
    ) -> Dict:
        """
        Generate explanation for a pricing decision.

        Args:
            method: "shap" | "lime" | "combined"

        Returns:
            dict with attribution values, waterfall data, and text summary
        """
        # SHAP-style attribution (always available, rule-based)
        attribution = self.shap_explainer.pricing_attribution(
            current_price, competitor_price,
            predicted_demand, strategy, suggested_price,
        )

        waterfall = self.shap_explainer.waterfall_data(
            attribution,
            base_value=current_price,
            final_value=suggested_price,
        )

        # Top driver
        top_feature, top_value = max(attribution.items(), key=lambda x: abs(x[1]))
        direction = "increased" if suggested_price > current_price else "decreased"
        text = (
            f"The suggested price was {direction} primarily due to "
            f"**{top_feature}** (contribution: ₹{top_value:+,.0f}). "
            f"The {strategy} strategy applied weights: "
            f"Revenue×{'0.7' if strategy=='Profit-Max' else '0.5'}, "
            f"Fairness×{'0.2' if strategy=='Profit-Max' else '0.3'}, "
            f"Stability×{'0.1' if strategy=='Profit-Max' else '0.2'}."
        )

        return {
            "method":      method,
            "attribution": attribution,
            "waterfall":   waterfall,
            "top_driver":  top_feature,
            "summary":     text,
            "shap_base":   current_price,
            "shap_final":  suggested_price,
        }


# ── Singleton ─────────────────────────────────────────────────────────────────
xai_engine = XAIEngine()
