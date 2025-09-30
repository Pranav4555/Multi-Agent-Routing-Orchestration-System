"""
Fallback handler for routing failures and edge cases
"""

from typing import Dict, Any
import time
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

from models.schemas import (
    RouteDecision,
    RoutingResult,
    AgentResponse,
    AgentType,
    ExtractedEntities,
)
from utils.logger import get_logger
from utils.helpers import extract_entities

logger = get_logger(__name__)


class FallbackHandler:
    """
    Handles fallback scenarios when primary routing fails
    """

    def __init__(self, llm):
        self.llm = llm
        self.fallback_prompt = self._create_fallback_prompt()
        self.fallback_chain = LLMChain(llm=llm, prompt=self.fallback_prompt)

    def _create_fallback_prompt(self) -> PromptTemplate:
        """Create prompt template for fallback responses"""
        template = """You are a helpful customer service assistant providing general support.

The user's request could not be automatically routed to a specialized agent, so you need to provide helpful general assistance.

User Request: {input}
Error Context: {error_context}

Please provide a helpful response that:
1. Acknowledges the user's request
2. Provides general guidance or information
3. Offers to connect them with appropriate support if needed
4. Maintains a professional and helpful tone

If the request is unclear, ask clarifying questions to better understand their needs.
"""

        return PromptTemplate(
            template=template, input_variables=["input", "error_context"]
        )

    def handle_routing_error(
        self, user_input: str, error_message: str
    ) -> RoutingResult:
        """
        Handle routing errors with fallback response

        Args:
            user_input: Original user input
            error_message: Error that occurred during routing

        Returns:
            RoutingResult with fallback response
        """
        start_time = time.time()

        logger.warning(f"Handling routing error: {error_message}")

        try:
            # Generate fallback response
            fallback_response = self.fallback_chain.run(
                input=user_input, error_context=f"Routing error: {error_message}"
            )

            # Extract basic entities
            entities = extract_entities(user_input)

            # Create route decision for fallback
            route_decision = RouteDecision(
                agent=AgentType.CUSTOMER_CARE,
                confidence=0.3,
                reasoning=f"Fallback to customer care due to routing error: {error_message}",
                extracted_entities=entities,
            )

            # Create agent response
            agent_response = AgentResponse(
                agent="customer_care_fallback",
                response=fallback_response,
                entities_used=entities.dict(),
                success=True,
                processing_time=time.time() - start_time,
            )

            return RoutingResult(
                routing_decision=route_decision,
                agent_response=agent_response,
                success=False,  # Indicates fallback was used
                error=error_message,
                total_processing_time=time.time() - start_time,
            )

        except Exception as fallback_error:
            logger.error(f"Fallback handler failed: {str(fallback_error)}")
            return self._create_emergency_response(user_input, str(fallback_error))

    def handle_low_confidence_routing(
        self, user_input: str, route_decision: RouteDecision
    ) -> RoutingResult:
        """
        Handle cases where routing confidence is below threshold

        Args:
            user_input: Original user input
            route_decision: Low confidence route decision

        Returns:
            RoutingResult with clarification request or fallback
        """
        logger.info(
            f"Handling low confidence routing (confidence: {route_decision.confidence})"
        )

        # Create clarification prompt
        clarification_prompt = f"""I'd like to help you with your request: "{user_input}"

To provide you with the best assistance, could you please clarify:
- What specific type of help do you need?
- Is this related to a product recommendation, technical issue, billing question, or general inquiry?

This will help me connect you with the right specialist who can best address your needs."""

        entities = extract_entities(user_input)

        agent_response = AgentResponse(
            agent="clarification_bot",
            response=clarification_prompt,
            entities_used=entities.dict(),
            success=True,
        )

        return RoutingResult(
            routing_decision=route_decision,
            agent_response=agent_response,
            success=True,
            total_processing_time=0.1,
        )

    def handle_ambiguous_input(self, user_input: str) -> RoutingResult:
        """
        Handle ambiguous or unclear user input

        Args:
            user_input: Unclear user input

        Returns:
            RoutingResult with clarification request
        """
        logger.info("Handling ambiguous input")

        clarification_response = """I want to make sure I understand your request correctly. 

Could you please provide a bit more detail about what you're looking for? For example:
- Are you looking for product recommendations?
- Do you need help with an order or technical issue?
- Do you have a billing or account question?
- Or is there something else I can help you with?

The more specific you can be, the better I can assist you!"""

        entities = ExtractedEntities()

        route_decision = RouteDecision(
            agent=AgentType.CUSTOMER_CARE,
            confidence=0.2,
            reasoning="Input too ambiguous for confident routing",
            extracted_entities=entities,
        )

        agent_response = AgentResponse(
            agent="clarification_bot",
            response=clarification_response,
            entities_used=entities.dict(),
            success=True,
        )

        return RoutingResult(
            routing_decision=route_decision, agent_response=agent_response, success=True
        )

    def _create_emergency_response(
        self, user_input: str, error_message: str
    ) -> RoutingResult:
        """
        Create emergency response when all else fails

        Args:
            user_input: Original user input
            error_message: Final error message

        Returns:
            Basic RoutingResult with emergency response
        """
        emergency_response = """I apologize, but I'm experiencing some technical difficulties right now. 

Please try again in a few moments, or if this is urgent, you can:
- Contact our support team directly
- Send an email with your request
- Try rephrasing your question

Thank you for your patience!"""

        entities = ExtractedEntities()

        route_decision = RouteDecision(
            agent=AgentType.CUSTOMER_CARE,
            confidence=0.1,
            reasoning=f"Emergency fallback due to system error: {error_message}",
            extracted_entities=entities,
        )

        agent_response = AgentResponse(
            agent="emergency_fallback",
            response=emergency_response,
            entities_used=entities.dict(),
            success=False,
            error=error_message,
        )

        return RoutingResult(
            routing_decision=route_decision,
            agent_response=agent_response,
            success=False,
            error=f"System error: {error_message}",
        )
