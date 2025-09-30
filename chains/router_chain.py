"""
LangChain RouterChain implementation for multi-agent routing
"""

from typing import Dict, Any, List, Optional, Tuple
import json
import time
from langchain.chains.router import MultiPromptChain
from langchain.chains import LLMChain
from langchain.chains.router.llm_router import LLMRouterChain, RouterOutputParser
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from config.settings import config_manager
from prompts import (
    PROFILING_PROMPT_TEMPLATE,
    TICKETING_PROMPT_TEMPLATE,
    TROUBLESHOOTING_PROMPT_TEMPLATE,
    CUSTOMERCARE_PROMPT_TEMPLATE,
)
from models.schemas import RouteDecision, RoutingResult, AgentResponse, AgentType
from utils.logger import get_logger
from utils.helpers import timing_decorator, extract_entities
from .fallback_chain import FallbackHandler

logger = get_logger(__name__)


class MultiAgentRouter:
    """
    Advanced router using LangChain's MultiPromptChain for agent selection
    """

    def __init__(self, llm=None):
        """Initialize the router with LLM and agent configurations"""
        if llm is None:
            config = config_manager.openai_config
            self.llm = ChatOpenAI(
                api_key=config["api_key"],
                model=config["model"],
                temperature=config["temperature"],
            )
        else:
            self.llm = llm

        self.fallback_handler = FallbackHandler(self.llm)
        self.agent_chains = self._create_agent_chains()
        self.router_chain = self._create_router_chain()
        self.multi_prompt_chain = self._create_multi_prompt_chain()

        # Statistics tracking
        self.routing_stats = {
            "total_requests": 0,
            "successful_routes": 0,
            "fallback_usage": 0,
            "agent_usage": {agent: 0 for agent in self.agent_chains.keys()},
            "average_confidence": 0.0,
            "total_confidence": 0.0,
        }

        logger.info("MultiAgentRouter initialized with LangChain RouterChain")

    def _create_agent_chains(self) -> Dict[str, LLMChain]:
        """Create individual LLM chains for each agent"""
        return {
            "profiling": LLMChain(
                llm=self.llm, prompt=PROFILING_PROMPT_TEMPLATE, verbose=False
            ),
            "ticketing": LLMChain(
                llm=self.llm, prompt=TICKETING_PROMPT_TEMPLATE, verbose=False
            ),
            "troubleshooting": LLMChain(
                llm=self.llm, prompt=TROUBLESHOOTING_PROMPT_TEMPLATE, verbose=False
            ),
            "customer_care": LLMChain(
                llm=self.llm, prompt=CUSTOMERCARE_PROMPT_TEMPLATE, verbose=False
            ),
        }

    def _create_router_chain(self) -> LLMRouterChain:
        """Create the router chain for agent selection"""
        router_template = self._create_router_template()

        router_prompt = PromptTemplate(
            template=router_template,
            input_variables=["input"],
            output_parser=RouterOutputParser(),
        )

        router_chain = LLMRouterChain.from_llm(
            llm=self.llm, prompt=router_prompt, verbose=False
        )

        return router_chain

    def _create_router_template(self) -> str:
        """Create router template based on agent configurations"""
        agent_descriptions = []

        for agent_name, config in config_manager.agent_configs.items():
            description = f"{agent_name}: {config['description']}"
            keywords = ", ".join(config.get("keywords", [])[:8])
            examples = self._get_agent_examples(agent_name)

            agent_info = f"""- {description}
  Keywords: {keywords}
  Examples: {examples}"""
            agent_descriptions.append(agent_info)

        template = f"""Given a raw text input to a language model, select the model prompt best suited for the input.
You will be given the names of the available prompts and a description of what the prompt is best suited for.
You may also revise the original input if you think that revising it will ultimately lead to a better response from the language model.

<< FORMATTING >>
Return a markdown code snippet with a JSON object formatted to look like:
{{{{
"destination": string \\ name of the prompt to use or "DEFAULT"
"next_inputs": string \\ a potentially modified version of the original input
}}}}

REMEMBER: "destination" MUST be one of the candidate prompt names specified below OR it can be "DEFAULT" if the input is not well suited for any of the candidate prompts.
REMEMBER: "next_inputs" can just be the original input if you don't think any modifications are needed.

<< CANDIDATE PROMPTS >>
{chr(10).join(agent_descriptions)}

<< INPUT >>
{{input}}

<< OUTPUT (must include ```json and end with ```) >>"""

        return template

    def _get_agent_examples(self, agent_name: str) -> str:
        """Get example inputs for each agent type"""
        examples = {
            "profiling": '"I need product recommendations", "Show me items similar to my last order"',
            "ticketing": '"Create a ticket for my issue", "I want to complain about poor service"',
            "troubleshooting": '"Payment failed with error 500", "The website isn\'t working properly"',
            "customer_care": '"I need general help", "Can I speak to a human representative?"',
        }
        return examples.get(agent_name, '"General inquiry"')

    def _create_multi_prompt_chain(self) -> MultiPromptChain:
        """Create MultiPromptChain for complete routing solution"""
        destination_chains = {}

        for agent_name, chain in self.agent_chains.items():
            destination_chains[agent_name] = chain

        multi_prompt_chain = MultiPromptChain(
            router_chain=self.router_chain,
            destination_chains=destination_chains,
            default_chain=self.agent_chains["customer_care"],
            verbose=False,
        )

        return multi_prompt_chain

    @timing_decorator
    def route_request(
        self, user_input: str, context: Dict[str, Any] = None
    ) -> RoutingResult:
        """
        Route user request to appropriate agent using LangChain RouterChain

        Args:
            user_input: User's input text
            context: Optional context information

        Returns:
            RoutingResult with routing decision and agent response
        """
        start_time = time.time()
        self.routing_stats["total_requests"] += 1

        try:
            logger.info(f"Routing request: {user_input[:100]}...")

            # Validate input
            if not user_input or not user_input.strip():
                return self.fallback_handler.handle_ambiguous_input(
                    "Empty input provided"
                )

            # Sanitize input
            cleaned_input = user_input.strip()
            if len(cleaned_input) > 2000:
                cleaned_input = cleaned_input[:1997] + "..."
                logger.warning("Input truncated due to length")

            # Extract entities from input
            entities = extract_entities(cleaned_input)

            # Get routing decision from router chain
            router_result = self.router_chain.invoke({"input": cleaned_input})
            selected_agent, confidence, reasoning = self._parse_router_result(
                router_result
            )

            # Check confidence threshold
            min_confidence = config_manager.routing_config.get(
                "confidence_threshold", 0.7
            )
            if confidence < min_confidence:
                logger.info(
                    f"Low confidence routing ({confidence:.2f}), using fallback logic"
                )
                return self._handle_low_confidence_routing(
                    cleaned_input, selected_agent, confidence, entities
                )

            # Execute the selected agent
            agent_response = self._execute_agent(
                selected_agent, cleaned_input, entities, context
            )

            # Create route decision
            route_decision = RouteDecision(
                agent=AgentType(selected_agent.lower()),
                confidence=confidence,
                reasoning=reasoning
                or f"Routed by LangChain RouterChain to {selected_agent}",
                extracted_entities=entities,
            )

            # Update statistics
            self.routing_stats["successful_routes"] += 1
            self.routing_stats["agent_usage"][selected_agent] += 1
            self.routing_stats["total_confidence"] += confidence
            self.routing_stats["average_confidence"] = (
                self.routing_stats["total_confidence"]
                / self.routing_stats["successful_routes"]
            )

            # Create final result
            routing_result = RoutingResult(
                routing_decision=route_decision,
                agent_response=agent_response,
                success=True,
                total_processing_time=time.time() - start_time,
            )

            logger.info(
                f"Successfully routed to {selected_agent} agent (confidence: {confidence:.2f})"
            )
            return routing_result

        except Exception as e:
            logger.error(f"Error in routing: {str(e)}")
            self.routing_stats["fallback_usage"] += 1
            return self.fallback_handler.handle_routing_error(user_input, str(e))

    def _parse_router_result(self, router_result: Any) -> Tuple[str, float, str]:
        """Parse the router result to extract destination, confidence, and reasoning"""
        try:
            if isinstance(router_result, dict):
                # invoke() returns a dict with 'destination' and 'next_inputs'
                destination = router_result.get("destination", "customer_care")

                # Handle nested dict in next_inputs
                next_inputs = router_result.get("next_inputs", {})
                if isinstance(next_inputs, dict):
                    original_input = next_inputs.get("input", "")
                else:
                    original_input = str(next_inputs)

                confidence = self._estimate_routing_confidence(
                    destination, original_input
                )
                reasoning = f"RouterChain selected {destination}"

            else:
                # Handle string responses (fallback for older versions)
                json_str = str(router_result).strip()

                # Handle different markdown code block formats
                if "```json" in json_str:
                    # Extract JSON from markdown code block
                    parts = json_str.split("```json")
                    if len(parts) > 1:
                        json_content = parts[1].split("```")[0].strip()
                        json_str = json_content
                elif "```" in json_str:
                    # Handle generic code blocks
                    parts = json_str.split("```")
                    if len(parts) >= 3:
                        json_str = parts[1].strip()
                    elif len(parts) >= 2:
                        json_str = parts[1].strip()

                # Clean up any remaining formatting
                json_str = json_str.strip()
                if json_str.startswith("json"):
                    json_str = json_str[4:].strip()

                router_data = json.loads(json_str)
                destination = router_data.get("destination", "customer_care")

                # Handle both string and dict formats for next_inputs
                next_inputs = router_data.get("next_inputs", {})
                if isinstance(next_inputs, dict):
                    original_input = next_inputs.get("input", "")
                elif isinstance(next_inputs, str):
                    original_input = next_inputs
                else:
                    original_input = str(next_inputs)

                confidence = self._estimate_routing_confidence(
                    destination, original_input
                )
                reasoning = f"RouterChain analysis selected {destination}"

            # Handle DEFAULT destination
            if destination == "DEFAULT" or destination.lower() == "default":
                destination = "customer_care"
                confidence = 0.3
                reasoning = "No specific agent matched, defaulting to customer care"

            # Validate destination exists
            if destination not in self.agent_chains:
                logger.warning(
                    f"Unknown agent '{destination}', defaulting to customer_care"
                )
                destination = "customer_care"
                confidence = 0.3
                reasoning = f"Unknown agent '{destination}', using fallback"

            return destination, confidence, reasoning

        except (json.JSONDecodeError, KeyError, AttributeError, IndexError) as e:
            logger.warning(f"Failed to parse router result: {e}, using fallback")
            return "customer_care", 0.3, f"Router parsing failed: {e}"

    def _estimate_routing_confidence(
        self, selected_agent: str, input_text: str
    ) -> float:
        """Estimate confidence based on keyword matching"""
        if not input_text or selected_agent not in config_manager.agent_configs:
            return 0.3

        agent_config = config_manager.agent_configs[selected_agent]
        keywords = agent_config.get("keywords", [])

        if not keywords:
            return 0.5  # Neutral confidence if no keywords defined

        input_lower = input_text.lower()
        matches = sum(1 for keyword in keywords if keyword.lower() in input_lower)

        if matches == 0:
            return 0.3

        # Calculate keyword-based confidence
        keyword_confidence = min(matches / len(keywords) * 2, 1.0)

        # Bonus for exact word matches
        input_words = set(input_text.lower().split())
        keyword_words = set(keyword.lower() for keyword in keywords)
        exact_matches = len(input_words.intersection(keyword_words))

        if exact_matches > 0:
            keyword_confidence = min(keyword_confidence + (exact_matches * 0.1), 1.0)

        return max(keyword_confidence, 0.3)

    def _handle_low_confidence_routing(
        self, user_input: str, selected_agent: str, confidence: float, entities
    ) -> RoutingResult:
        """Handle low confidence routing with clarification or fallback"""
        route_decision = RouteDecision(
            agent=AgentType(selected_agent.lower()),
            confidence=confidence,
            reasoning=f"Low confidence routing to {selected_agent}",
            extracted_entities=entities,
        )

        return self.fallback_handler.handle_low_confidence_routing(
            user_input, route_decision
        )

    def _execute_agent(
        self, agent_name: str, user_input: str, entities, context: Dict[str, Any] = None
    ) -> AgentResponse:
        """Execute the selected agent with the user input"""
        start_time = time.time()

        try:
            agent_input = {
                "input": user_input,
                "entities": json.dumps(entities.dict(), indent=2) if entities else "{}",
            }

            if context:
                agent_input["context"] = json.dumps(context, indent=2)

            agent_chain = self.agent_chains[agent_name]
            response = agent_chain.invoke(agent_input)["text"]

            return AgentResponse(
                agent=agent_name,
                response=response,
                entities_used=entities.dict() if entities else {},
                success=True,
                processing_time=time.time() - start_time,
            )

        except Exception as e:
            logger.error(f"Error executing {agent_name} agent: {e}")
            return AgentResponse(
                agent=agent_name,
                response=f"I apologize, but I'm experiencing technical difficulties. Please try again or contact support.",
                entities_used=entities.dict() if entities else {},
                success=False,
                error=str(e),
                processing_time=time.time() - start_time,
            )

    def get_available_agents(self) -> List[Dict[str, Any]]:
        """Get list of available agents and their capabilities"""
        agents = []
        for agent_name, config in config_manager.agent_configs.items():
            agents.append(
                {
                    "name": agent_name,
                    "description": config.get("description", ""),
                    "keywords": config.get("keywords", []),
                    "confidence_threshold": config.get("confidence_threshold", 0.7),
                    "usage_count": self.routing_stats["agent_usage"].get(agent_name, 0),
                }
            )
        return agents

    def update_agent_config(self, agent_name: str, config_updates: Dict[str, Any]):
        """Update configuration for a specific agent"""
        if agent_name in config_manager.agent_configs:
            config_manager.agent_configs[agent_name].update(config_updates)

            # Recreate router chain with updated config
            self.router_chain = self._create_router_chain()
            self.multi_prompt_chain = self._create_multi_prompt_chain()

            logger.info(f"Updated configuration for {agent_name} agent")
        else:
            logger.error(f"Agent {agent_name} not found")

    def add_custom_agent(
        self, agent_name: str, agent_chain: LLMChain, config: Dict[str, Any]
    ):
        """Add a custom agent to the routing system"""
        # Add to agent chains
        self.agent_chains[agent_name] = agent_chain

        # Add to config
        config_manager.agent_configs[agent_name] = config

        # Initialize stats
        self.routing_stats["agent_usage"][agent_name] = 0

        # Recreate routing components
        self.router_chain = self._create_router_chain()
        self.multi_prompt_chain = self._create_multi_prompt_chain()

        logger.info(f"Added custom agent: {agent_name}")

    def get_routing_stats(self) -> Dict[str, Any]:
        """Get comprehensive routing statistics"""
        stats = self.routing_stats.copy()

        if stats["total_requests"] > 0:
            stats["success_rate"] = stats["successful_routes"] / stats["total_requests"]
            stats["fallback_rate"] = stats["fallback_usage"] / stats["total_requests"]
        else:
            stats["success_rate"] = 0.0
            stats["fallback_rate"] = 0.0

        total_agent_usage = sum(stats["agent_usage"].values())
        if total_agent_usage > 0:
            stats["agent_distribution"] = {
                agent: count / total_agent_usage
                for agent, count in stats["agent_usage"].items()
            }
        else:
            stats["agent_distribution"] = {}

        return stats

    def reset_stats(self):
        """Reset routing statistics"""
        self.routing_stats = {
            "total_requests": 0,
            "successful_routes": 0,
            "fallback_usage": 0,
            "agent_usage": {agent: 0 for agent in self.agent_chains.keys()},
            "average_confidence": 0.0,
            "total_confidence": 0.0,
        }
        logger.info("Routing statistics reset")

    def health_check(self) -> Dict[str, Any]:
        """Perform health check on the routing system"""
        health_status = {
            "status": "healthy",
            "timestamp": time.time(),
            "components": {},
            "issues": [],
        }

        # Check LLM availability
        try:
            test_response = self.llm.predict("Health check test")
            health_status["components"]["llm"] = "healthy"
        except Exception as e:
            health_status["components"]["llm"] = "unhealthy"
            health_status["issues"].append(f"LLM error: {str(e)}")
            health_status["status"] = "degraded"

        # Check agent chains
        for agent_name, chain in self.agent_chains.items():
            try:
                if chain and hasattr(chain, "llm"):
                    health_status["components"][f"agent_{agent_name}"] = "healthy"
                else:
                    health_status["components"][f"agent_{agent_name}"] = "unhealthy"
                    health_status["issues"].append(f"Agent {agent_name} chain invalid")
                    health_status["status"] = "degraded"
            except Exception as e:
                health_status["components"][f"agent_{agent_name}"] = "unhealthy"
                health_status["issues"].append(f"Agent {agent_name} error: {str(e)}")
                health_status["status"] = "degraded"

        # Check router chain
        try:
            if self.router_chain:
                health_status["components"]["router"] = "healthy"
            else:
                health_status["components"]["router"] = "unhealthy"
                health_status["issues"].append("Router chain not initialized")
                health_status["status"] = "degraded"
        except Exception as e:
            health_status["components"]["router"] = "unhealthy"
            health_status["issues"].append(f"Router error: {str(e)}")
            health_status["status"] = "degraded"

        # Overall status
        if health_status["issues"]:
            health_status["status"] = (
                "unhealthy" if len(health_status["issues"]) > 2 else "degraded"
            )

        return health_status
