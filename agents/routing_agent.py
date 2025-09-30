"""
Main routing agent that orchestrates the multi-agent system
"""

from typing import Dict, Any, Optional, List
import time


# Import routers
from chains.router_chain import MultiAgentRouter
from config.settings import config_manager
from models.schemas import RoutingResult
from utils.logger import get_logger
from utils.helpers import sanitize_input, timing_decorator

logger = get_logger(__name__)


class RoutingAgent:
    """
    Main routing agent that serves as the entry point for all user requests
    """

    def __init__(self, llm=None):
        """Initialize the routing agent with LLM and router chain"""
        if llm is None:
            config = config_manager.openai_config
            provider = config.get("provider", "gemini")

            if provider == "gemini":
                # Initialize Google Gemini API
                try:
                    from langchain_google_genai import ChatGoogleGenerativeAI

                    self.llm = ChatGoogleGenerativeAI(
                        google_api_key=config["api_key"],
                        model=config["model"],
                        temperature=config["temperature"],
                    )
                    logger.info("Using Google Gemini API for AI responses")
                except ImportError:
                    logger.error("Please install: pip install langchain-google-genai")
                    raise

            elif provider == "grok":
                # Initialize Grok API
                from langchain_openai import ChatOpenAI

                self.llm = ChatOpenAI(
                    api_key=config["api_key"],
                    model=config["model"],
                    temperature=config["temperature"],
                    base_url=config["base_url"],
                )
                logger.info("Using Grok API for AI responses")

            else:
                # OpenAI (default)
                from langchain_openai import ChatOpenAI

                self.llm = ChatOpenAI(
                    api_key=config["api_key"],
                    model=config["model"],
                    temperature=config["temperature"],
                )
                logger.info("Using OpenAI API")
        else:
            self.llm = llm

        # Initialize the router with configured LLM
        self.router = MultiAgentRouter(self.llm)
        self.session_context = {}
        logger.info("RoutingAgent initialized successfully")

    @timing_decorator
    def process_request(
        self,
        user_input: str,
        session_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> RoutingResult:
        """Process user request and route to appropriate agent"""
        cleaned_input = sanitize_input(user_input)

        if session_id and session_id in self.session_context:
            session_data = self.session_context[session_id]
            if context:
                context.update(session_data)
            else:
                context = session_data

        logger.info(
            f"Processing request from session {session_id}: {cleaned_input[:100]}..."
        )

        try:
            result = self.router.route_request(cleaned_input, context)

            if session_id:
                self._update_session_context(session_id, cleaned_input, result)

            logger.info(
                f"Request routed to {result.routing_decision.agent} "
                f"with confidence {result.routing_decision.confidence}"
            )

            return result

        except Exception as e:
            logger.error(f"Error processing request: {str(e)}")

            if hasattr(self.router, "fallback_handler"):
                return self.router.fallback_handler.handle_routing_error(
                    cleaned_input, str(e)
                )
            else:
                # Fallback response
                from models.schemas import RouteDecision, AgentResponse, AgentType
                from utils.helpers import extract_entities

                entities = extract_entities(cleaned_input)
                route_decision = RouteDecision(
                    agent=AgentType.CUSTOMER_CARE,
                    confidence=0.3,
                    reasoning=f"System fallback due to error: {str(e)}",
                    extracted_entities=entities,
                )

                agent_response = AgentResponse(
                    agent="customer_care",
                    response="I apologize, but I'm experiencing some technical difficulties. How can I help you?",
                    entities_used=(
                        entities.model_dump()
                        if hasattr(entities, "model_dump")
                        else entities.dict()
                    ),
                    success=False,
                    error=str(e),
                )

                return RoutingResult(
                    routing_decision=route_decision,
                    agent_response=agent_response,
                    success=False,
                    error=str(e),
                )

    def start_session(
        self, session_id: str, initial_context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, str]:
        """Start a new conversation session"""
        self.session_context[session_id] = {
            "started_at": time.time(),
            "message_count": 0,
            "agent_history": [],
            "context": initial_context or {},
        }
        logger.info(f"Started new session: {session_id}")
        return {
            "session_id": session_id,
            "status": "active",
            "message": "Session started successfully",
        }

    def end_session(self, session_id: str) -> Dict[str, Any]:
        """End a conversation session and return summary"""
        if session_id not in self.session_context:
            return {"error": "Session not found"}

        session_data = self.session_context[session_id]
        session_summary = {
            "session_id": session_id,
            "duration": time.time() - session_data["started_at"],
            "total_messages": session_data["message_count"],
            "agents_used": list(set(session_data["agent_history"])),
            "ended_at": time.time(),
        }
        del self.session_context[session_id]
        logger.info(f"Ended session {session_id}: {session_summary}")
        return session_summary

    def get_session_info(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get information about an active session"""
        if session_id not in self.session_context:
            return None
        session_data = self.session_context[session_id]
        return {
            "session_id": session_id,
            "started_at": session_data["started_at"],
            "message_count": session_data["message_count"],
            "agents_used": list(set(session_data["agent_history"])),
            "is_active": True,
        }

    def get_available_agents(self) -> List[Dict[str, Any]]:
        """Get list of available agents"""
        return self.router.get_available_agents()

    def get_routing_statistics(self) -> Dict[str, Any]:
        """Get routing performance statistics"""
        return self.router.get_routing_stats()

    def _update_session_context(
        self, session_id: str, user_input: str, result: RoutingResult
    ):
        """Update session context with new interaction"""
        if session_id in self.session_context:
            session_data = self.session_context[session_id]
            session_data["message_count"] += 1
            session_data["agent_history"].append(result.routing_decision.agent.value)
            session_data["last_interaction"] = time.time()

            if "recent_topics" not in session_data:
                session_data["recent_topics"] = []

            session_data["recent_topics"].append(
                {
                    "input": user_input[:100],
                    "agent": result.routing_decision.agent.value,
                    "timestamp": time.time(),
                }
            )
            session_data["recent_topics"] = session_data["recent_topics"][-5:]
