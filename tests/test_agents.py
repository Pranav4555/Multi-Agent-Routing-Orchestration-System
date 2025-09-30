"""
Unit tests for agent implementations
"""

import pytest
from unittest.mock import Mock, patch
from langchain_openai import ChatOpenAI

from agents import (
    RoutingAgent,
    ProfilingAgent,
    TicketingAgent,
    TroubleshootingAgent,
    CustomerCareAgent,
)
from models.schemas import AgentType


class TestRoutingAgent:
    """Test cases for RoutingAgent"""

    @pytest.fixture
    def mock_llm(self):
        return Mock(spec=ChatOpenAI)

    @pytest.fixture
    def routing_agent(self, mock_llm):
        with patch("agents.routing_agent.config_manager"):
            return RoutingAgent(mock_llm)

    def test_process_request_basic(self, routing_agent):
        """Test basic request processing"""
        with patch.object(routing_agent.router, "route_request") as mock_route:
            mock_route.return_value = Mock(
                routing_decision=Mock(agent=AgentType.PROFILING)
            )

            result = routing_agent.process_request("I need product recommendations")

            assert result is not None
            mock_route.assert_called_once()

    def test_start_session(self, routing_agent):
        """Test session initialization"""
        result = routing_agent.start_session("test_session_123")

        assert result["session_id"] == "test_session_123"
        assert result["status"] == "active"
        assert "test_session_123" in routing_agent.session_context

    def test_end_session(self, routing_agent):
        """Test session termination"""
        # Start a session first
        routing_agent.start_session("test_session_456")

        # End the session
        result = routing_agent.end_session("test_session_456")

        assert result["session_id"] == "test_session_456"
        assert "test_session_456" not in routing_agent.session_context


class TestProfilingAgent:
    """Test cases for ProfilingAgent"""

    @pytest.fixture
    def mock_llm(self):
        return Mock(spec=ChatOpenAI)

    @pytest.fixture
    def profiling_agent(self, mock_llm):
        return ProfilingAgent(mock_llm)

    def test_execute_with_customer_id(self, profiling_agent):
        """Test execution with customer ID"""
        with patch.object(profiling_agent.chain, "run") as mock_run:
            mock_run.return_value = "Here are your personalized recommendations..."

            result = profiling_agent.execute(
                "Show me product recommendations", {"customer_id": "CUST123"}
            )

            assert result["success"] is True
            assert result["agent"] == "profiling"
            assert "analysis_data" in result

    def test_analyze_purchase_intent(self, profiling_agent):
        """Test purchase intent analysis"""
        result = profiling_agent.analyze_purchase_intent("I want to buy a new laptop")

        assert "primary_intent" in result
        assert result["primary_intent"] in [
            "high_intent",
            "browse_intent",
            "comparison_intent",
            "information_intent",
            "general_inquiry",
        ]


class TestTicketingAgent:
    """Test cases for TicketingAgent"""

    @pytest.fixture
    def mock_llm(self):
        return Mock(spec=ChatOpenAI)

    @pytest.fixture
    def ticketing_agent(self, mock_llm):
        return TicketingAgent(mock_llm)

    def test_execute_create_ticket(self, ticketing_agent):
        """Test ticket creation"""
        with patch.object(ticketing_agent.chain, "run") as mock_run:
            mock_run.return_value = "I've created a ticket for your issue..."

            result = ticketing_agent.execute(
                "I have a problem with my order", {"issue_type": "order_problem"}
            )

            assert result["success"] is True
            assert result["agent"] == "ticketing"
            assert "sentiment_analysis" in result
            assert "ticket_action" in result

    def test_sentiment_analysis(self, ticketing_agent):
        """Test sentiment analysis functionality"""
        result = ticketing_agent.get_sentiment_summary(
            "I'm very frustrated with this service"
        )

        assert "sentiment" in result
        assert result["sentiment"] in [
            "very_negative",
            "negative",
            "neutral",
            "positive",
            "very_positive",
        ]


class TestTroubleshootingAgent:
    """Test cases for TroubleshootingAgent"""

    @pytest.fixture
    def mock_llm(self):
        return Mock(spec=ChatOpenAI)

    @pytest.fixture
    def troubleshooting_agent(self, mock_llm):
        return TroubleshootingAgent(mock_llm)

    def test_execute_with_error_code(self, troubleshooting_agent):
        """Test execution with error codes"""
        with patch.object(troubleshooting_agent.chain, "run") as mock_run:
            mock_run.return_value = "Here's how to resolve the 500 error..."

            result = troubleshooting_agent.execute(
                "I'm getting a 500 error when trying to checkout", {"error_code": "500"}
            )

            assert result["success"] is True
            assert result["agent"] == "troubleshooting"
            assert "issue_analysis" in result
            assert "error_summary" in result

    def test_error_code_extraction(self, troubleshooting_agent):
        """Test error code extraction"""
        codes = troubleshooting_agent._extract_error_codes(
            "Payment failed with error 500 and code PAYMENT_TIMEOUT"
        )

        assert "500" in codes or "PAYMENT_TIMEOUT" in codes


class TestCustomerCareAgent:
    """Test cases for CustomerCareAgent"""

    @pytest.fixture
    def mock_llm(self):
        return Mock(spec=ChatOpenAI)

    @pytest.fixture
    def customer_care_agent(self, mock_llm):
        return CustomerCareAgent(mock_llm)

    def test_execute_escalation_request(self, customer_care_agent):
        """Test escalation to human agent"""
        with patch.object(customer_care_agent.chain, "run") as mock_run:
            mock_run.return_value = "I'll connect you with a human representative..."

            result = customer_care_agent.execute("I want to speak to a manager", {})

            assert result["success"] is True
            assert result["agent"] == "customer_care"
            assert result["care_action"] == "escalate_to_human"

    def test_complaint_handling(self, customer_care_agent):
        """Test complaint handling"""
        with patch.object(customer_care_agent.chain, "run") as mock_run:
            mock_run.return_value = (
                "I understand your frustration and will help resolve this..."
            )

            result = customer_care_agent.execute(
                "This service is terrible and I'm very disappointed", {}
            )

            assert result["success"] is True
            assert result["care_action"] in ["handle_complaint", "general_assistance"]


# Integration tests
class TestAgentIntegration:
    """Integration tests for agent interactions"""

    @pytest.fixture
    def mock_llm(self):
        return Mock(spec=ChatOpenAI)

    def test_routing_to_profiling_agent(self, mock_llm):
        """Test complete routing to profiling agent"""
        with patch("agents.routing_agent.config_manager"):
            routing_agent = RoutingAgent(mock_llm)

            # Mock the router to return profiling agent
            with patch.object(routing_agent.router, "route_request") as mock_route:
                mock_result = Mock()
                mock_result.routing_decision.agent = AgentType.PROFILING
                mock_result.success = True
                mock_route.return_value = mock_result

                result = routing_agent.process_request("I need product recommendations")

                assert result.routing_decision.agent == AgentType.PROFILING


# Run tests
if __name__ == "__main__":
    pytest.main([__file__])
