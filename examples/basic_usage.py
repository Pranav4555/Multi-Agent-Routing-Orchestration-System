"""
Basic usage examples for the routing agent system
"""

import os
import sys
from pathlib import Path

# Add src to path for imports
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from agents.routing_agent import RoutingAgent
from utils.logger import setup_logger


def main():
    """
    Demonstrate basic usage of the routing agent system
    """
    # Setup logging
    logger = setup_logger("examples")

    print("🤖 LangChain Multi-Agent Routing System - Basic Usage Examples")
    print("=" * 70)

    # Initialize the routing agent
    try:
        routing_agent = RoutingAgent()
        logger.info("Routing agent initialized successfully")
    except Exception as e:
        print(f"❌ Error initializing routing agent: {e}")
        print("💡 Make sure your .env file is configured with OPENAI_API_KEY")
        return

    # Example test cases
    test_cases = [
        {
            "input": "I need product recommendations based on my previous purchases",
            "expected_agent": "profiling",
            "description": "Product recommendation request",
        },
        {
            "input": "I want to create a ticket for my billing issue",
            "expected_agent": "ticketing",
            "description": "Ticket creation request",
        },
        {
            "input": "My payment failed with error code 500",
            "expected_agent": "troubleshooting",
            "description": "Technical troubleshooting request",
        },
        {
            "input": "I need help with my account",
            "expected_agent": "customer_care",
            "description": "General customer care request",
        },
        {
            "input": "Hello, I'm not sure what I need",
            "expected_agent": "customer_care",
            "description": "Ambiguous request (should default to customer care)",
        },
    ]

    # Process each test case
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n📝 Test Case {i}: {test_case['description']}")
        print(f"Input: \"{test_case['input']}\"")
        print("-" * 50)

        try:
            # Process the request
            result = routing_agent.process_request(test_case["input"])

            # Display results
            if result.success:
                routed_agent = result.routing_decision.agent.value
                confidence = result.routing_decision.confidence

                print(f"✅ Routed to: {routed_agent}")
                print(f"🎯 Confidence: {confidence:.2f}")
                print(f"💭 Reasoning: {result.routing_decision.reasoning}")

                # Check if routing matches expectation
                if routed_agent == test_case["expected_agent"]:
                    print("✅ Routing matched expectation!")
                else:
                    print(
                        f"⚠️  Expected {test_case['expected_agent']}, got {routed_agent}"
                    )

                # Show agent response (truncated)
                response = (
                    result.agent_response.response[:200] + "..."
                    if len(result.agent_response.response) > 200
                    else result.agent_response.response
                )
                print(f"🤖 Agent Response: {response}")

            else:
                print(f"❌ Processing failed: {result.error}")

        except Exception as e:
            print(f"❌ Error processing request: {e}")
            logger.error(f"Error in test case {i}: {e}")

    # Demonstrate session management
    print(f"\n🔄 Session Management Demo")
    print("-" * 50)

    session_id = "demo_session_001"

    # Start session
    session_info = routing_agent.start_session(session_id)
    print(f"Started session: {session_info}")

    # Process some requests in the session
    session_requests = [
        "Hi, I need help",
        "I want to buy a laptop",
        "What about headphones?",
    ]

    for request in session_requests:
        result = routing_agent.process_request(request, session_id=session_id)
        print(
            f'Request: "{request}" -> Routed to: {result.routing_decision.agent.value}'
        )

    # Get session info
    session_info = routing_agent.get_session_info(session_id)
    print(f"Session info: {session_info}")

    # End session
    session_summary = routing_agent.end_session(session_id)
    print(f"Session summary: {session_summary}")

    print(f"\n✅ Basic usage examples completed!")
    print("💡 Check the logs for detailed information about the routing process.")


if __name__ == "__main__":
    main()
