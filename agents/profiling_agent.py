"""
Profiling agent for customer analysis and product recommendations
"""

from typing import Dict, Any
import json
from langchain.chains import LLMChain

from prompts.profiling_prompt import PROFILING_PROMPT_TEMPLATE
from tools.product_tool import ProductRecommendationEngine
from utils.logger import get_logger
from utils.helpers import timing_decorator

logger = get_logger(__name__)


class ProfilingAgent:
    """
    Agent specialized in customer profiling and product recommendations
    """

    def __init__(self, llm):
        self.llm = llm
        self.chain = LLMChain(llm=llm, prompt=PROFILING_PROMPT_TEMPLATE)
        self.product_engine = ProductRecommendationEngine()
        self.agent_name = "profiling"

        logger.info("ProfilingAgent initialized")

    @timing_decorator
    def execute(self, user_prompt: str, entities: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute profiling agent logic

        Args:
            user_prompt: User's request
            entities: Extracted entities from the request

        Returns:
            Agent response with recommendations
        """
        try:
            logger.info(f"ProfilingAgent executing for prompt: {user_prompt[:100]}")

            # Extract customer information
            customer_id = entities.get("customer_id")

            # Perform customer analysis if customer_id is available
            analysis_results = {}
            if customer_id:
                analysis_results = self._perform_customer_analysis(customer_id)

            # Generate LLM response with analysis context
            entities_str = json.dumps(entities, indent=2)
            analysis_str = (
                json.dumps(analysis_results, indent=2)
                if analysis_results
                else "No customer data available"
            )

            # Enhance the prompt with analysis data
            enhanced_input = f"{user_prompt}\n\nCustomer Analysis: {analysis_str}"

            response = self.chain.run(input=enhanced_input, entities=entities_str)

            # Add analysis results to response
            return {
                "agent": self.agent_name,
                "response": response,
                "entities_used": entities,
                "analysis_data": analysis_results,
                "success": True,
            }

        except Exception as e:
            logger.error(f"ProfilingAgent execution error: {str(e)}")
            return {
                "agent": self.agent_name,
                "response": f"I apologize, but I'm having trouble generating personalized recommendations right now. Please try again or contact our support team for assistance.",
                "entities_used": entities,
                "success": False,
                "error": str(e),
            }

    def _perform_customer_analysis(self, customer_id: str) -> Dict[str, Any]:
        """
        Perform comprehensive customer analysis

        Args:
            customer_id: Customer identifier

        Returns:
            Complete analysis results
        """
        try:
            # Get customer order history
            order_history = self.product_engine.get_previous_orders(customer_id)

            # Assess ordering patterns
            order_analysis = self.product_engine.assess_orders(order_history)

            # Compare with current products
            product_comparison = self.product_engine.compare_with_current_products(
                order_analysis
            )

            # Generate probabilistic recommendations
            probabilistic_results = self.product_engine.get_probabilistic_products(
                product_comparison
            )

            # Get final recommendations
            final_recommendations = self.product_engine.recommend_products(
                probabilistic_results
            )

            return {
                "order_history": order_history,
                "customer_analysis": order_analysis,
                "product_matches": product_comparison,
                "probability_analysis": probabilistic_results,
                "recommendations": final_recommendations,
            }

        except Exception as e:
            logger.error(f"Customer analysis error: {str(e)}")
            return {}

    def get_quick_recommendations(
        self, category: str = None, budget_range: tuple = None
    ) -> Dict[str, Any]:
        """
        Get quick recommendations without full customer analysis

        Args:
            category: Optional product category filter
            budget_range: Optional (min_price, max_price) tuple

        Returns:
            Quick recommendation results
        """
        try:
            # Mock quick recommendations based on popular items
            mock_profile = {
                "customer_type": "regular",
                "average_order_value": 50.0,
                "favorite_categories": (
                    {category: 3} if category else {"electronics": 3}
                ),
            }

            comparison = self.product_engine.compare_with_current_products(mock_profile)
            probabilistic = self.product_engine.get_probabilistic_products(comparison)
            recommendations = self.product_engine.recommend_products(
                probabilistic, max_recommendations=3
            )

            return recommendations

        except Exception as e:
            logger.error(f"Quick recommendations error: {str(e)}")
            return {"recommendations": [], "error": str(e)}

    def analyze_purchase_intent(self, user_input: str) -> Dict[str, Any]:
        """
        Analyze user's purchase intent from their input

        Args:
            user_input: User's message

        Returns:
            Purchase intent analysis
        """
        intent_keywords = {
            "high_intent": [
                "buy",
                "purchase",
                "need",
                "want",
                "looking for",
                "shopping for",
            ],
            "browse_intent": [
                "show me",
                "what do you have",
                "options",
                "browse",
                "see",
            ],
            "comparison_intent": ["compare", "versus", "vs", "difference", "better"],
            "information_intent": ["tell me about", "information", "details", "specs"],
        }

        user_lower = user_input.lower()
        intent_scores = {}

        for intent, keywords in intent_keywords.items():
            score = sum(1 for keyword in keywords if keyword in user_lower)
            if score > 0:
                intent_scores[intent] = score

        if intent_scores:
            primary_intent = max(intent_scores, key=intent_scores.get)
            confidence = intent_scores[primary_intent] / len(
                intent_keywords[primary_intent]
            )
        else:
            primary_intent = "general_inquiry"
            confidence = 0.3

        return {
            "primary_intent": primary_intent,
            "confidence": min(confidence, 1.0),
            "all_scores": intent_scores,
        }
