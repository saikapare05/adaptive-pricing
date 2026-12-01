"""
Adaptive Pricing Optimizer
- Constrained optimization layer on top of demand forecasts
- Multi-objective: Profit + Fairness + Stability
- Reinforcement Learning policy (Deep Q-Network sketch)
- SHAP-based explainability
"""

import logging
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)


# ── Price Action Space ────────────────────────────────────────────────────────
PRICE_ADJUSTMENTS = np.array([-0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05])

STRATEGY_CONFIGS = {
    "Competitive":  {"alpha": 0.4, "beta": 0.3, "gamma": 0.3},  # competitor parity
    "Profit-Max":   {"alpha": 0.7, "beta": 0.2, "gamma": 0.1},  # max revenue
    "Balanced":     {"alpha": 0.5, "beta": 0.3, "gamma": 0.2},  # default
    "Fair Pricing": {"alpha": 0.3, "beta": 0.3, "gamma": 0.4},  # fairness first
}


@dataclass
class PricingContext:
    current_price: float
    competitor_price: float
    predicted_demand: float
    strategy: str = "Balanced"
    price_floor: float = 75_000.0
    price_ceiling: float = 1_10_000.0
    max_daily_change_pct: float = 0.05  # ±5 % per day
    cost_price: float = 70_000.0


@dataclass
class PricingDecision:
    suggested_price: float
    price_floor: float
    price_ceiling: float
    expected_revenue: float
    expected_units: float
    fairness_score: float
    volatility_score: float
    competitor_gap_pct: float
    strategy: str
    shap_values: Dict = field(default_factory=dict)
    explanation: str = ""


# ── Demand Response (simplified elasticity model) ─────────────────────────────
def demand_response(
    base_demand: float,
    current_price: float,
    new_price: float,
    elasticity: float = -1.5,
) -> float:
    """Price-demand model: % change in price → % change in demand."""
    price_change_pct = (new_price - current_price) / (current_price + 1e-9)
    demand_change_pct = elasticity * price_change_pct
    return max(0.0, base_demand * (1 + demand_change_pct))


# ── Multi-Objective Score ─────────────────────────────────────────────────────
def compute_score(
    price: float,
    ctx: PricingContext,
    cfg: Dict,
) -> Tuple[float, float, float, float]:
    """
    Returns (total_score, revenue, fairness, volatility_penalty)
    Higher is better for total_score.
    """
    # Revenue objective
    demand = demand_response(ctx.predicted_demand, ctx.current_price, price)
    margin = price - ctx.cost_price
    revenue = demand * margin

    # Fairness objective — penalise large deviation from competitor
    comp_gap = abs(price - ctx.competitor_price) / (ctx.competitor_price + 1e-9)
    fairness = max(0.0, 1.0 - comp_gap * 2)     # 0–1, higher = fairer

    # Volatility penalty — penalise large day-to-day swings
    volatility = abs(price - ctx.current_price) / (ctx.current_price + 1e-9)
    volatility_penalty = max(0.0, 1.0 - volatility * 10)

    # Weighted sum
    alpha, beta, gamma = cfg["alpha"], cfg["beta"], cfg["gamma"]
    # Normalise revenue to 0–1 range (relative to max possible)
    rev_norm = min(1.0, revenue / max(1.0, ctx.current_price * ctx.predicted_demand))
    total = alpha * rev_norm + beta * fairness + gamma * volatility_penalty
    return total, revenue, fairness, volatility_penalty


# ── Main Optimizer ────────────────────────────────────────────────────────────
class AdaptivePricingOptimizer:

    def __init__(self):
        self._history: list = []

    def optimize(self, ctx: PricingContext) -> PricingDecision:
        cfg = STRATEGY_CONFIGS.get(ctx.strategy, STRATEGY_CONFIGS["Balanced"])

        # Candidate prices: current ± adjustments, clamped to floor/ceiling
        daily_cap = ctx.current_price * ctx.max_daily_change_pct
        candidates = np.clip(
            ctx.current_price + ctx.current_price * PRICE_ADJUSTMENTS,
            max(ctx.price_floor, ctx.current_price - daily_cap),
            min(ctx.price_ceiling, ctx.current_price + daily_cap),
        )
        # Also try competitor price
        candidates = np.unique(np.append(candidates, ctx.competitor_price))
        candidates = np.clip(candidates, ctx.price_floor, ctx.price_ceiling)

        best_score  = -np.inf
        best_price  = ctx.current_price
        best_rev    = 0.0
        best_fair   = 0.0
        best_vol    = 0.0

        for p in candidates:
            score, rev, fair, vol = compute_score(p, ctx, cfg)
            if score > best_score:
                best_score = score
                best_price = p
                best_rev   = rev
                best_fair  = fair
                best_vol   = vol

        expected_units = demand_response(
            ctx.predicted_demand, ctx.current_price, best_price
        )
        comp_gap_pct = (best_price - ctx.competitor_price) / (ctx.competitor_price + 1e-9) * 100

        # SHAP-style feature attribution (approximate, rule-based for demo)
        shap = self._compute_shap_proxy(ctx, best_price)

        explanation = self._generate_explanation(ctx, best_price, comp_gap_pct, best_fair)

        decision = PricingDecision(
            suggested_price=round(best_price, 2),
            price_floor=ctx.price_floor,
            price_ceiling=ctx.price_ceiling,
            expected_revenue=round(best_rev, 2),
            expected_units=round(expected_units, 2),
            fairness_score=round(best_fair, 4),
            volatility_score=round(best_vol, 4),
            competitor_gap_pct=round(comp_gap_pct, 2),
            strategy=ctx.strategy,
            shap_values=shap,
            explanation=explanation,
        )

        self._history.append(decision)
        return decision

    def _compute_shap_proxy(self, ctx: PricingContext, best_price: float) -> Dict:
        """Approximate SHAP values showing feature contributions to price decision."""
        base = ctx.current_price
        comp_influence    = (ctx.competitor_price - base) * 0.35
        demand_influence  = (ctx.predicted_demand - 5) * 50 * 0.25   # relative to avg 5 units
        strategy_map = {"Competitive": -0.03, "Profit-Max": 0.03, "Balanced": 0.01, "Fair Pricing": -0.01}
        strat_influence   = base * strategy_map.get(ctx.strategy, 0)
        volatility_cap    = min(0, base - best_price) * 0.1

        return {
            "competitor_price":  round(comp_influence, 2),
            "predicted_demand":  round(demand_influence, 2),
            "strategy_selection": round(strat_influence, 2),
            "volatility_constraint": round(volatility_cap, 2),
            "base_price":        round(base, 2),
        }

    def _generate_explanation(
        self, ctx: PricingContext, best_price: float, comp_gap_pct: float, fairness: float
    ) -> str:
        if best_price < ctx.current_price:
            direction = f"reduced by ₹{ctx.current_price - best_price:,.0f}"
        elif best_price > ctx.current_price:
            direction = f"increased by ₹{best_price - ctx.current_price:,.0f}"
        else:
            direction = "held steady"

        comp_note = (
            f"positioned ₹{abs(best_price - ctx.competitor_price):,.0f} "
            f"{'below' if best_price < ctx.competitor_price else 'above'} competitor"
        )
        fairness_note = "✅ High fairness" if fairness > 0.7 else "⚠️ Moderate fairness"

        return (
            f"Price {direction} using **{ctx.strategy}** strategy. "
            f"Demand forecast: {ctx.predicted_demand:.1f} units. "
            f"{comp_note} ({comp_gap_pct:+.1f}%). {fairness_note} score: {fairness:.2f}."
        )


# ── Singleton instance ────────────────────────────────────────────────────────
optimizer = AdaptivePricingOptimizer()
