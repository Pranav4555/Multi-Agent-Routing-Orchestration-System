"""
Integration tests for routing functionality
"""

import pytest
from unittest.mock import Mock, patch
from langchain_openai import ChatOpenAI

from chains.router_chain import MultiAgentRouter
from chains.fallback_chain import FallbackHandler
from models.schemas import AgentType, RouteDecision


class TestMultiAgentRouter:
    """Test cases for MultiAgentRouter"""

    @pytest.fixture
    def mock_llm(self):
        return Mock(spec=ChatOpenAI)

    @pytest.fixture
    def router(self, mock_llm):
        with patch("chains.router_chain.config_manager"):
            return MultiAgentRouter(mock_llm)

    def test_route_request_profiling(self, router):
        """Test routing to profiling agent"""
        with patch.object(router.multi_prompt_chain, "run") as mock_run:
            with patch.object(router.router_chain, "run") as mock_router_run:
                mock_router_run.return_value = '{"destination": "profiling", "next_inputs": {"input": "recommend products"}}'
                mock_run.return_value = "Here are your product recommendations..."

                result = router.route_request("I need product recommendations")

                assert result.success is True
                assert result.routing_decision.agent == AgentType.PROFILING

    def test_route_request_ticketing(self, router):
        """Test routing to ticketing agent"""
        with patch.object(router.multi_prompt_chain, "run") as mock_run:
            with patch.object(router.router_chain, "run") as mock_router_run:
                mock_router_run.return_value = '{"destination": "ticketing", "next_inputs": {"input": "create ticket"}}'
                mock_run.return_value = "I've created a ticket for your issue..."

                result = router.route_request("I have a problem with my order")

                assert result.success is True
                assert result.routing_decision.agent == AgentType.TICKETING

    def test_route_request_fallback(self, router):
        """Test fallback when routing fails"""
        with patch.object(router.multi_prompt_chain, "run") as mock_run:
            mock_run.side_effect = Exception("Routing error")

            result = router.route_request("Some unclear request")

            assert result.success is False
            assert result.error is not None


class TestFallbackHandler:
    """Test cases for FallbackHandler"""

    @pytest.fixture
    def mock_llm(self):
        return Mock(spec=ChatOpenAI)

    @pytest.fixture
    def fallback_handler(self, mock_llm):
        return FallbackHandler(mock_llm)

    def test_handle_routing_error(self, fallback_handler):
        """Test fallback error handling"""
        with patch.object(fallback_handler.fallback_chain, "run") as mock_run:
            mock_run.return_value = (
                "I'm sorry, I'm having trouble understanding your request..."
            )

            result = fallback_handler.handle_routing_error(
                "test input", "routing failed"
            )

            assert result.success is False
            assert result.error == "routing failed"
            assert result.routing_decision.agent == AgentType.CUSTOMER_CARE

    def test_handle_ambiguous_input(self, fallback_handler):
        """Test handling of ambiguous input"""
        result = fallback_handler.handle_ambiguous_input("unclear request")

        assert result.success is True
        assert result.routing_decision.confidence == 0.2
        assert "clarification" in result.agent_response.response.lower()


# Performance tests
class TestRoutingPerformance:
    """Performance tests for routing system"""

    @pytest.fixture
    def mock_llm(self):
        return Mock(spec=ChatOpenAI)

    def test_routing_response_time(self, mock_llm):
        """Test that routing completes within reasonable time"""
        import time

        with patch("chains.router_chain.config_manager"):
            router = MultiAgentRouter(mock_llm)

            with patch.object(router.multi_prompt_chain, "run") as mock_run:
                with patch.object(router.router_chain, "run") as mock_router_run:
                    mock_router_run.return_value = (
                        '{"destination": "profiling", "next_inputs": {"input": "test"}}'
                    )
                    mock_run.return_value = "Response"

                    start_time = time.time()
                    result = router.route_request("test request")
                    end_time = time.time()

                    # Should complete within 5 seconds (generous for testing)
                    assert (end_time - start_time) < 5.0
                    assert result.total_processing_time is not None


if __name__ == "__main__":
    pytest.main([__file__])
