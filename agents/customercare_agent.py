"""
Customer care agent for general inquiries and escalations
"""

import time
from typing import Dict, Any,List
import json
from langchain.chains import LLMChain

from prompts.customercare_prompt import CUSTOMERCARE_PROMPT_TEMPLATE
from tools.sentiment_tool import SentimentAnalyzer
from utils.logger import get_logger
from utils.helpers import timing_decorator

logger = get_logger(__name__)


class CustomerCareAgent:
    """
    Agent specialized in general customer care and escalations
    """

    def __init__(self, llm):
        self.llm = llm
        self.chain = LLMChain(llm=llm, prompt=CUSTOMERCARE_PROMPT_TEMPLATE)
        self.sentiment_analyzer = SentimentAnalyzer()
        self.agent_name = "customer_care"

        logger.info("CustomerCareAgent initialized")

    @timing_decorator
    def execute(self, user_prompt: str, entities: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute customer care agent logic

        Args:
            user_prompt: User's request
            entities: Extracted entities from the request

        Returns:
            Agent response with customer care actions
        """
        try:
            logger.info(f"CustomerCareAgent executing for prompt: {user_prompt[:100]}")

            # Analyze customer sentiment
            sentiment_analysis = self.sentiment_analyzer.analyze_sentiment(user_prompt)

            # Determine appropriate care action
            care_action = self._determine_care_action(
                user_prompt, sentiment_analysis, entities
            )

            # Execute care action
            action_results = self._execute_care_action(
                care_action, user_prompt, entities, sentiment_analysis
            )

            # Generate empathetic LLM response
            entities_str = json.dumps(entities, indent=2)
            context = {
                "sentiment": sentiment_analysis,
                "care_action": care_action,
                "action_results": action_results,
                "recommended_tone": self.sentiment_analyzer.get_response_tone_recommendation(
                    sentiment_analysis
                ),
            }
            context_str = json.dumps(context, indent=2)

            enhanced_input = f"{user_prompt}\n\nCustomer Care Context: {context_str}"

            response = self.chain.run(input=enhanced_input, entities=entities_str)

            return {
                "agent": self.agent_name,
                "response": response,
                "entities_used": entities,
                "sentiment_analysis": sentiment_analysis,
                "care_action": care_action,
                "action_results": action_results,
                "success": True,
            }

        except Exception as e:
            logger.error(f"CustomerCareAgent execution error: {str(e)}")
            return {
                "agent": self.agent_name,
                "response": "Thank you for contacting us. I want to help you, but I'm experiencing some technical difficulties right now. Please don't hesitate to reach out to our support team directly - they'll be happy to assist you with your inquiry.",
                "entities_used": entities,
                "success": False,
                "error": str(e),
            }

    def _determine_care_action(
        self, user_input: str, sentiment: Dict[str, Any], entities: Dict[str, Any]
    ) -> str:
        """
        Determine what customer care action is needed

        Args:
            user_input: User's input
            sentiment: Sentiment analysis results
            entities: Extracted entities

        Returns:
            Care action type
        """
        user_lower = user_input.lower()

        # Check for escalation keywords
        escalation_keywords = [
            "speak to",
            "talk to",
            "manager",
            "supervisor",
            "human",
            "person",
            "representative",
        ]
        if any(keyword in user_lower for keyword in escalation_keywords):
            return "escalate_to_human"

        # Check for complaint patterns
        if (
            sentiment["sentiment"] in ["negative", "very_negative"]
            or "complaint" in entities.get("issue_type", "").lower()
        ):
            return "handle_complaint"

        # Check for general help requests
        help_keywords = ["help", "support", "information", "question", "inquiry"]
        if any(keyword in user_lower for keyword in help_keywords):
            return "provide_general_help"

        # Check for feedback
        feedback_keywords = ["feedback", "suggestion", "recommend", "improve"]
        if any(keyword in user_lower for keyword in feedback_keywords):
            return "collect_feedback"

        return "general_assistance"

    def _execute_care_action(
        self,
        action: str,
        user_input: str,
        entities: Dict[str, Any],
        sentiment: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Execute the determined customer care action

        Args:
            action: Care action to execute
            user_input: User's input
            entities: Extracted entities
            sentiment: Sentiment analysis

        Returns:
            Action execution results
        """
        if action == "escalate_to_human":
            return self._escalate_to_human(user_input, entities, sentiment)
        elif action == "handle_complaint":
            return self._handle_complaint(user_input, entities, sentiment)
        elif action == "provide_general_help":
            return self._provide_general_help(user_input, entities)
        elif action == "collect_feedback":
            return self._collect_feedback(user_input, entities, sentiment)
        else:
            return self._provide_general_assistance(user_input, entities, sentiment)

    def _escalate_to_human(
        self, user_input: str, entities: Dict[str, Any], sentiment: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Escalate to human customer care representative"""
        try:
            # Prepare escalation context
            escalation_context = {
                "customer_request": user_input[:300],  # Truncate for privacy
                "customer_sentiment": sentiment["sentiment"],
                "urgency": sentiment["urgency"],
                "entities": entities,
                "escalation_reason": "Customer requested human assistance",
            }

            # Generate escalation ticket
            escalation_id = f"ESC-{int(time.time())}"

            logger.info(f"Escalation created: {escalation_id}")

            return {
                "action": "escalate_to_human",
                "escalation_id": escalation_id,
                "estimated_wait_time": self._estimate_wait_time(sentiment["urgency"]),
                "escalation_context": escalation_context,
                "success": True,
                "message": "Escalation to human representative initiated",
            }

        except Exception as e:
            logger.error(f"Escalation error: {str(e)}")
            return {"action": "escalate_to_human", "success": False, "error": str(e)}

    def _handle_complaint(
        self, user_input: str, entities: Dict[str, Any], sentiment: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Handle customer complaints with empathy"""
        try:
            # Categorize the complaint
            complaint_category = self._categorize_complaint(user_input)

            # Log complaint for management review
            complaint_id = f"COMP-{int(time.time())}"

            complaint_data = {
                "complaint_id": complaint_id,
                "category": complaint_category,
                "sentiment_score": sentiment["sentiment_score"],
                "urgency": sentiment["urgency"],
                "customer_emotions": sentiment["emotions"],
                "summary": (
                    user_input[:200] + "..." if len(user_input) > 200 else user_input
                ),
            }

            logger.warning(f"Complaint logged: {complaint_id} - {complaint_category}")

            return {
                "action": "handle_complaint",
                "complaint_id": complaint_id,
                "category": complaint_category,
                "priority_level": self._determine_complaint_priority(sentiment),
                "complaint_data": complaint_data,
                "follow_up_required": True,
                "success": True,
                "message": "Complaint has been logged and will be reviewed by management",
            }

        except Exception as e:
            logger.error(f"Complaint handling error: {str(e)}")
            return {"action": "handle_complaint", "success": False, "error": str(e)}

    def _provide_general_help(
        self, user_input: str, entities: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Provide general help and guidance"""
        try:
            # Identify help topic
            help_topic = self._identify_help_topic(user_input)

            # Get relevant resources
            resources = self._get_help_resources(help_topic)

            return {
                "action": "provide_general_help",
                "help_topic": help_topic,
                "resources": resources,
                "self_service_options": self._get_self_service_options(help_topic),
                "success": True,
                "message": "General help information provided",
            }

        except Exception as e:
            logger.error(f"General help error: {str(e)}")
            return {"action": "provide_general_help", "success": False, "error": str(e)}

    def _collect_feedback(
        self, user_input: str, entities: Dict[str, Any], sentiment: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Collect and process customer feedback"""
        try:
            feedback_type = (
                "positive"
                if sentiment["sentiment"] in ["positive", "very_positive"]
                else "improvement"
            )

            feedback_id = f"FB-{int(time.time())}"

            feedback_data = {
                "feedback_id": feedback_id,
                "type": feedback_type,
                "content": user_input,
                "sentiment": sentiment["sentiment"],
                "customer_info": entities,
            }

            logger.info(f"Feedback collected: {feedback_id} - {feedback_type}")

            return {
                "action": "collect_feedback",
                "feedback_id": feedback_id,
                "feedback_type": feedback_type,
                "acknowledgment": "Thank you for your valuable feedback",
                "feedback_data": feedback_data,
                "success": True,
            }

        except Exception as e:
            logger.error(f"Feedback collection error: {str(e)}")
            return {"action": "collect_feedback", "success": False, "error": str(e)}

    def _provide_general_assistance(
        self, user_input: str, entities: Dict[str, Any], sentiment: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Provide general customer assistance"""
        return {
            "action": "general_assistance",
            "assistance_type": "information_and_guidance",
            "tone_recommendation": self.sentiment_analyzer.get_response_tone_recommendation(
                sentiment
            ),
            "success": True,
            "message": "General assistance provided",
        }

    def _categorize_complaint(self, user_input: str) -> str:
        """Categorize the type of complaint"""
        user_lower = user_input.lower()

        categories = {
            "product_quality": ["quality", "defective", "broken", "damaged"],
            "service_quality": ["service", "rude", "unhelpful", "slow response"],
            "billing": ["charge", "billing", "overcharged", "refund"],
            "delivery": ["delivery", "shipping", "late", "never arrived"],
            "technical": ["website", "app", "technical", "not working"],
            "general": ["disappointed", "unsatisfied", "complaint"],
        }

        for category, keywords in categories.items():
            if any(keyword in user_lower for keyword in keywords):
                return category

        return "general"

    def _determine_complaint_priority(self, sentiment: Dict[str, Any]) -> str:
        """Determine complaint priority based on sentiment"""
        if (
            sentiment["sentiment"] == "very_negative"
            or sentiment["urgency"] == "critical"
        ):
            return "high"
        elif sentiment["sentiment"] == "negative" or sentiment["urgency"] == "high":
            return "medium"
        else:
            return "low"

    def _identify_help_topic(self, user_input: str) -> str:
        """Identify what help topic the user needs"""
        user_lower = user_input.lower()

        topics = {
            "account": ["account", "profile", "settings", "personal"],
            "orders": ["order", "purchase", "tracking", "delivery"],
            "payments": ["payment", "billing", "card", "refund"],
            "technical": ["technical", "website", "app", "login"],
            "products": ["product", "item", "catalog", "search"],
            "general": ["help", "information", "how to", "guide"],
        }

        for topic, keywords in topics.items():
            if any(keyword in user_lower for keyword in keywords):
                return topic

        return "general"

    def _get_help_resources(self, topic: str) -> List[str]:
        """Get relevant help resources for a topic"""
        resources = {
            "account": [
                "Account Settings Guide",
                "Profile Management FAQ",
                "Privacy Settings",
            ],
            "orders": ["Order Tracking Guide", "Delivery Information", "Return Policy"],
            "payments": ["Payment Methods Guide", "Billing FAQ", "Refund Process"],
            "technical": [
                "Technical Support Guide",
                "Troubleshooting FAQ",
                "System Requirements",
            ],
            "products": ["Product Catalog", "Search Tips", "Product Comparison Guide"],
            "general": ["General FAQ", "Getting Started Guide", "Contact Information"],
        }

        return resources.get(topic, ["General FAQ", "Contact Support"])

    def _get_self_service_options(self, topic: str) -> List[str]:
        """Get self-service options for a topic"""
        options = {
            "account": [
                "Update profile online",
                "Reset password",
                "Manage notifications",
            ],
            "orders": ["Track order online", "View order history", "Download receipts"],
            "payments": [
                "Update payment methods",
                "View billing history",
                "Request refund online",
            ],
            "technical": [
                "Check system status",
                "Clear browser cache",
                "Update browser",
            ],
            "products": [
                "Browse catalog",
                "Use search filters",
                "Read product reviews",
            ],
            "general": ["Browse FAQ", "Contact support", "Live chat"],
        }

        return options.get(topic, ["Browse FAQ", "Contact support"])

    def _estimate_wait_time(self, urgency: str) -> str:
        """Estimate wait time for human agent"""
        wait_times = {
            "critical": "0-5 minutes",
            "high": "5-15 minutes",
            "medium": "15-30 minutes",
            "low": "30-60 minutes",
        }
        return wait_times.get(urgency, "15-30 minutes")
