"""
Ticketing agent for issue tracking and sentiment analysis
"""

from typing import Dict, Any,List
import json
from langchain.chains import LLMChain

from prompts.ticketing_prompt import TICKETING_PROMPT_TEMPLATE
from tools.sentiment_tool import SentimentAnalyzer
from tools.summarization_tool import ConversationSummarizer
from utils.logger import get_logger
from utils.helpers import timing_decorator

logger = get_logger(__name__)


class TicketingAgent:
    """
    Agent specialized in ticket management and sentiment analysis
    """

    def __init__(self, llm):
        self.llm = llm
        self.chain = LLMChain(llm=llm, prompt=TICKETING_PROMPT_TEMPLATE)
        self.sentiment_analyzer = SentimentAnalyzer()
        self.summarizer = ConversationSummarizer()
        self.agent_name = "ticketing"

        logger.info("TicketingAgent initialized")

    @timing_decorator
    def execute(self, user_prompt: str, entities: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute ticketing agent logic

        Args:
            user_prompt: User's request
            entities: Extracted entities from the request

        Returns:
            Agent response with ticketing actions
        """
        try:
            logger.info(f"TicketingAgent executing for prompt: {user_prompt[:100]}")

            # Analyze sentiment
            sentiment_analysis = self.sentiment_analyzer.analyze_sentiment(user_prompt)

            # Determine ticket action needed
            ticket_action = self._determine_ticket_action(user_prompt, entities)

            # Execute ticket action
            action_results = self._execute_ticket_action(
                ticket_action, user_prompt, entities, sentiment_analysis
            )

            # Generate LLM response with context
            entities_str = json.dumps(entities, indent=2)
            context = {
                "sentiment": sentiment_analysis,
                "ticket_action": ticket_action,
                "action_results": action_results,
            }
            context_str = json.dumps(context, indent=2)

            enhanced_input = f"{user_prompt}\n\nContext: {context_str}"

            response = self.chain.run(input=enhanced_input, entities=entities_str)

            return {
                "agent": self.agent_name,
                "response": response,
                "entities_used": entities,
                "sentiment_analysis": sentiment_analysis,
                "ticket_action": ticket_action,
                "action_results": action_results,
                "success": True,
            }

        except Exception as e:
            logger.error(f"TicketingAgent execution error: {str(e)}")
            return {
                "agent": self.agent_name,
                "response": "I apologize for the inconvenience. I'm having trouble processing your request right now. Please contact our support team directly or try again later.",
                "entities_used": entities,
                "success": False,
                "error": str(e),
            }

    def _determine_ticket_action(
        self, user_input: str, entities: Dict[str, Any]
    ) -> str:
        """
        Determine what ticket action is needed

        Args:
            user_input: User's input
            entities: Extracted entities

        Returns:
            Action type (create, update, close, status_check)
        """
        user_lower = user_input.lower()

        # Check for existing ticket ID
        if entities.get("ticket_id"):
            if any(word in user_lower for word in ["update", "add", "new information"]):
                return "update"
            elif any(
                word in user_lower for word in ["close", "resolved", "fixed", "done"]
            ):
                return "close"
            elif any(word in user_lower for word in ["status", "check", "progress"]):
                return "status_check"
            else:
                return "update"  # Default for existing ticket
        else:
            # New ticket creation
            if any(
                word in user_lower
                for word in ["create", "new", "issue", "problem", "complaint"]
            ):
                return "create"
            else:
                return "create"  # Default for new issues

    def _execute_ticket_action(
        self,
        action: str,
        user_input: str,
        entities: Dict[str, Any],
        sentiment: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Execute the determined ticket action

        Args:
            action: Action to execute
            user_input: User's input
            entities: Extracted entities
            sentiment: Sentiment analysis results

        Returns:
            Action execution results
        """
        if action == "create":
            return self._create_ticket(user_input, entities, sentiment)
        elif action == "update":
            return self._update_ticket(entities.get("ticket_id"), user_input, sentiment)
        elif action == "close":
            return self._close_ticket(entities.get("ticket_id"), user_input)
        elif action == "status_check":
            return self._check_ticket_status(entities.get("ticket_id"))
        else:
            return {"error": "Unknown action"}

    def _create_ticket(
        self, user_input: str, entities: Dict[str, Any], sentiment: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create a new support ticket"""
        try:
            # Create comprehensive ticket summary
            ticket_data = self.summarizer.create_ticket_summary(
                user_input, {"customer_id": entities.get("customer_id")}
            )

            # Add sentiment information
            ticket_data["sentiment"] = sentiment

            # Determine priority based on sentiment and urgency
            if sentiment["urgency"] == "critical" or sentiment["sentiment"] in [
                "very_negative",
                "negative",
            ]:
                ticket_data["priority"] = "high"
            elif sentiment["urgency"] == "high":
                ticket_data["priority"] = "medium"

            logger.info(f"Created ticket: {ticket_data['ticket_id']}")

            return {
                "action": "create",
                "ticket_id": ticket_data["ticket_id"],
                "priority": ticket_data["priority"],
                "estimated_resolution": ticket_data["estimated_resolution"],
                "department": ticket_data["assigned_department"],
                "full_ticket_data": ticket_data,
                "success": True,
            }

        except Exception as e:
            logger.error(f"Ticket creation error: {str(e)}")
            return {"action": "create", "success": False, "error": str(e)}

    def _update_ticket(
        self, ticket_id: str, update_info: str, sentiment: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Update an existing ticket"""
        if not ticket_id:
            return {
                "action": "update",
                "success": False,
                "error": "No ticket ID provided",
            }

        try:
            # In production, this would update actual ticket database
            update_summary = self.summarizer.summarize_conversation(update_info)

            return {
                "action": "update",
                "ticket_id": ticket_id,
                "update_summary": update_summary["summary"],
                "new_priority": self._assess_priority_change(sentiment),
                "success": True,
                "message": f"Ticket {ticket_id} updated successfully",
            }

        except Exception as e:
            logger.error(f"Ticket update error: {str(e)}")
            return {"action": "update", "success": False, "error": str(e)}

    def _close_ticket(self, ticket_id: str, resolution_info: str) -> Dict[str, Any]:
        """Close a resolved ticket"""
        if not ticket_id:
            return {
                "action": "close",
                "success": False,
                "error": "No ticket ID provided",
            }

        try:
            # In production, this would close actual ticket in database
            return {
                "action": "close",
                "ticket_id": ticket_id,
                "resolution": (
                    resolution_info[:200] + "..."
                    if len(resolution_info) > 200
                    else resolution_info
                ),
                "closed_at": "current_timestamp",
                "success": True,
                "message": f"Ticket {ticket_id} closed successfully",
            }

        except Exception as e:
            logger.error(f"Ticket close error: {str(e)}")
            return {"action": "close", "success": False, "error": str(e)}

    def _check_ticket_status(self, ticket_id: str) -> Dict[str, Any]:
        """Check status of a ticket"""
        if not ticket_id:
            return {
                "action": "status_check",
                "success": False,
                "error": "No ticket ID provided",
            }

        try:
            # Mock ticket status - in production, query actual database
            return {
                "action": "status_check",
                "ticket_id": ticket_id,
                "status": "in_progress",
                "priority": "medium",
                "assigned_agent": "Support Team",
                "last_updated": "2 hours ago",
                "estimated_resolution": "1-2 business days",
                "success": True,
            }

        except Exception as e:
            logger.error(f"Status check error: {str(e)}")
            return {"action": "status_check", "success": False, "error": str(e)}

    def _assess_priority_change(self, sentiment: Dict[str, Any]) -> str:
        """Assess if ticket priority should change based on new sentiment"""
        if (
            sentiment["sentiment"] == "very_negative"
            or sentiment["urgency"] == "critical"
        ):
            return "high"
        elif sentiment["sentiment"] == "negative" or sentiment["urgency"] == "high":
            return "medium"
        else:
            return "low"

    def get_sentiment_summary(self, conversation: str) -> Dict[str, Any]:
        """Get detailed sentiment analysis for a conversation"""
        return self.sentiment_analyzer.analyze_sentiment(conversation)

    def create_ticket_from_conversation(
        self, conversation: str, customer_info: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """Create a ticket directly from a conversation"""
        return self.summarizer.create_ticket_summary(conversation, customer_info)
