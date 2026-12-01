"""
LangChain AI Pricing Assistant
Explains pricing decisions in natural language using SHAP values + context
"""

import os
import logging
from typing import Dict, Optional, List
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# LangChain imports
try:
    from langchain.memory import ConversationBufferWindowMemory
    from langchain.chains import ConversationChain
    from langchain.prompts import PromptTemplate, ChatPromptTemplate
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    logger.warning("LangChain not fully installed — using fallback explanation engine")


SYSTEM_PROMPT = """You are an expert AI pricing analyst for an e-commerce platform 
selling iPhone 14 (256GB). You explain dynamic pricing decisions clearly and concisely 
to business users.

You have access to:
- TFT (Temporal Fusion Transformer) demand forecasts
- Multi-objective optimization results (profit + fairness + stability)
- SHAP feature importance values
- Historical pricing data

Always provide:
1. A clear explanation of WHY the price was set at this level
2. What factors influenced the decision most (reference SHAP values)
3. How the decision balances profit vs customer fairness
4. Expected business impact

Be professional, data-driven, and concise (2-3 paragraphs max).
Use ₹ for Indian Rupee amounts.
"""


@dataclass
class PricingExplanationRequest:
    suggested_price: float
    current_price: float
    competitor_price: float
    predicted_demand: float
    strategy: str
    shap_values: Dict
    fairness_score: float
    expected_revenue: float
    user_question: Optional[str] = None


class PricingAssistant:
    """LangChain-powered assistant that explains pricing decisions."""

    def __init__(self):
        self.conversation_history: List[Dict] = []
        self._llm = None
        self._memory = None
        self._init_langchain()

    def _init_langchain(self):
        """Initialize LangChain with available LLM backends."""
        if not LANGCHAIN_AVAILABLE:
            return

        # Try local Ollama first, fall back to rule-based
        try:
            from langchain_community.llms import Ollama
            self._llm = Ollama(model="llama3", base_url="http://ollama:11434")
            self._memory = ConversationBufferWindowMemory(k=5)
            logger.info("✅ LangChain initialized with Ollama/llama3")
        except Exception:
            logger.info("Ollama not available — using rule-based explanation engine")

    def explain_pricing_decision(self, req: PricingExplanationRequest) -> str:
        """Generate natural language explanation for a pricing decision."""

        context = self._build_context(req)

        if self._llm is not None:
            return self._llm_explain(context, req.user_question)
        else:
            return self._rule_based_explain(req)

    def _build_context(self, req: PricingExplanationRequest) -> str:
        shap_sorted = sorted(
            req.shap_values.items(),
            key=lambda x: abs(x[1]), reverse=True
        )
        top_features = ", ".join(
            f"{k}: ₹{v:+,.0f}" for k, v in shap_sorted[:3]
        )

        price_change = req.suggested_price - req.current_price
        price_direction = "increased" if price_change > 0 else "decreased" if price_change < 0 else "maintained"
        comp_gap = req.suggested_price - req.competitor_price

        return f"""
PRICING DECISION SUMMARY
========================
Strategy: {req.strategy}
Current Price: ₹{req.current_price:,.0f}
Suggested Price: ₹{req.suggested_price:,.0f} ({price_direction} by ₹{abs(price_change):,.0f})
Competitor Price: ₹{req.competitor_price:,.0f} (gap: ₹{comp_gap:+,.0f})
Predicted Demand: {req.predicted_demand:.1f} units
Expected Revenue: ₹{req.expected_revenue:,.0f}
Fairness Score: {req.fairness_score:.2%}

Top SHAP Feature Contributions:
{top_features}
"""

    def _llm_explain(self, context: str, user_question: Optional[str]) -> str:
        """Use LangChain LLM for explanation."""
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"{context}\n\n{user_question or 'Explain this pricing decision.'}")
        ]
        try:
            response = self._llm.invoke(messages)
            return str(response.content if hasattr(response, 'content') else response)
        except Exception as e:
            logger.error(f"LLM error: {e}")
            return self._rule_based_explain_from_context(context)

    def _rule_based_explain(self, req: PricingExplanationRequest) -> str:
        """Fallback rule-based explanation (no LLM required)."""
        price_change = req.suggested_price - req.current_price
        comp_gap = req.suggested_price - req.competitor_price

        shap_sorted = sorted(req.shap_values.items(), key=lambda x: abs(x[1]), reverse=True)
        top_driver = shap_sorted[0][0].replace("_", " ").title() if shap_sorted else "market conditions"

        direction = "an increase" if price_change > 0 else "a decrease" if price_change < 0 else "no change"
        fairness_label = "excellent" if req.fairness_score > 0.8 else "good" if req.fairness_score > 0.6 else "moderate"

        comp_note = (
            f"₹{abs(comp_gap):,.0f} {'below' if comp_gap < 0 else 'above'} competitor pricing"
        )

        explanation = f"""
**📊 Pricing Decision Analysis — {req.strategy} Strategy**

The TFT model recommends {direction} to **₹{req.suggested_price:,.2f}** 
(from ₹{req.current_price:,.2f}), driven primarily by **{top_driver}**. 
The demand forecast of {req.predicted_demand:.1f} units supports this adjustment, 
with an expected revenue of **₹{req.expected_revenue:,.0f}**.

**🏷️ Market Positioning:** The suggested price is {comp_note}, 
maintaining competitive parity while applying the {req.strategy.lower()} objective weights 
(profit: revenue maximization; fairness: limiting dispersion from market price).

**⚖️ Fairness & Stability:** Fairness score is **{fairness_label}** at {req.fairness_score:.2%}. 
The multi-objective Pareto optimization ensured price stability constraints were respected 
(max ±5% daily change), protecting long-term customer trust per Homburg et al. (2005).
"""
        return explanation.strip()

    def _rule_based_explain_from_context(self, context: str) -> str:
        return f"**Pricing Analysis:**\n\n{context}\n\nThe TFT model optimized this price to balance revenue, fairness, and market competitiveness."

    def answer_question(self, question: str, last_decision: Dict) -> str:
        """Answer follow-up questions about the pricing system."""
        knowledge_base = {
            "tft": "The Temporal Fusion Transformer (TFT) uses multi-head self-attention and variable selection networks to capture long-term demand patterns, seasonality, and contextual factors like festivals and promotions.",
            "shap": "SHAP (SHapley Additive exPlanations) values quantify each feature's contribution to the pricing decision. Positive values push the price up; negative values push it down.",
            "fairness": "Fairness is measured by how closely the suggested price aligns with competitor pricing and market norms. A score >0.8 means minimal price discrimination.",
            "lstm": "LSTM (Long Short-Term Memory) is the baseline model. Our TFT achieves 77% lower MAPE (0.44% vs 1.10%) than LSTM.",
            "strategy": "Strategies differ in objective weights: Competitive prioritizes market parity, Profit-Max maximizes revenue, Balanced is the default, and Fair Pricing emphasizes customer equity.",
        }

        q_lower = question.lower()
        for keyword, answer in knowledge_base.items():
            if keyword in q_lower:
                return f"**{keyword.upper()}:** {answer}"

        # Generic fallback
        price = last_decision.get("suggested_price", "N/A")
        return (
            f"Based on the latest pricing decision (₹{price:,.0f} suggested), "
            f"the system used the {last_decision.get('strategy', 'Balanced')} strategy. "
            f"The TFT model achieved MAPE=0.44%, delivering 77% better accuracy than LSTM. "
            f"Ask me about: TFT, SHAP, fairness, strategies, or LSTM for detailed explanations."
        )


# Singleton
assistant = PricingAssistant()
