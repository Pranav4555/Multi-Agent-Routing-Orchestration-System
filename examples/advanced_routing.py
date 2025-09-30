"""
Advanced routing scenarios and edge cases
"""

import sys
from pathlib import Path
import time

# Add src to path for imports
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from agents.routing_agent import RoutingAgent
from chains.router_chain import MultiAgentRouter
from utils.logger import setup_logger


def main():
    """
    Demonstrate advanced routing scenarios
    """
    logger = setup_logger("advanced_examples")

    print("🚀 LangChain Multi-Agent Routing System - Advanced Examples")
    print("=" * 70)

    try:
        routing_agent = RoutingAgent()
    except Exception as e:
        print(f"❌ Error: {e}")
        return

    # Advanced test scenarios
    advanced_scenarios = [
        {
            "name": "Multi-intent Request",
            "input": "I want to buy headphones but I'm also having trouble with my last order being damaged",
            "description": "Request with multiple intents (product + issue)",
        },
        {
            "name": "Context-Rich Request",
            "input": "Customer ID CUST12345 - I need recommendations similar to order ORD98765 but in a different color",
            "description": "Request with specific customer and order context",
        },
        {
            "name": "Technical with Urgency",
            "input": "URGENT: Transaction TX789 failed with error 500, need immediate help as this is blocking our production system",
            "description": "High urgency technical issue with specific identifiers",
        },
        {
            "name": "Emotional Customer",
            "input": "I'm extremely frustrated and disappointed. This is the third time my order has been wrong! I want to speak to a manager RIGHT NOW!",
            "description": "High emotion request requiring escalation",
        },
        {
            "name": "Ticket Update",
            "input": "I want to update ticket TKT-20250927 with additional information about the payment issue",
            "description": "Existing ticket update request",
        },
        {
            "name": "Complex Technical Query",
            "input": "My API integration is failing with 403 errors on POST requests to /api/v1/orders endpoint, but GET requests work fine. Transaction logs show authentication success but authorization failure.",
            "description": "Detailed technical troubleshooting scenario",
        },
        {
            "name": "Ambiguous Intent",
            "input": "Hi there, I have a question about something",
            "description": "Very vague request requiring clarification",
        },
        {
            "name": "Multi-entity Request",
            "input": "Customer CUST999 needs refund for order ORD456 and wants product recommendations for category electronics under $200",
            "description": "Multiple entities and mixed intentions",
        },
    ]

    # Process each advanced scenario
    for i, scenario in enumerate(advanced_scenarios, 1):
        print(f"\n🎯 Scenario {i}: {scenario['name']}")
        print(f"Description: {scenario['description']}")
        print(f"Input: \"{scenario['input']}\"")
        print("-" * 70)

        try:
            # Measure processing time
            start_time = time.time()
            result = routing_agent.process_request(scenario["input"])
            processing_time = time.time() - start_time

            if result.success:
                # Display detailed routing information
                print(
                    f"✅ Successfully routed to: {result.routing_decision.agent.value}"
                )
                print(f"🎯 Confidence: {result.routing_decision.confidence:.3f}")
                print(f"⏱️  Processing time: {processing_time:.3f}s")
                print(f"💭 Reasoning: {result.routing_decision.reasoning}")

                # Show extracted entities
                if result.routing_decision.extracted_entities:
                    entities = result.routing_decision.extracted_entities
                    print(f"🔍 Extracted entities:")
                    for key, value in entities.dict().items():
                        if value:
                            print(f"   - {key}: {value}")

                # Show agent response (truncated for readability)
                response = result.agent_response.response
                if len(response) > 300:
                    response = response[:297] + "..."
                print(f"🤖 Agent response: {response}")

                # Performance metrics
                if (
                    hasattr(result.agent_response, "processing_time")
                    and result.agent_response.processing_time
                ):
                    print(
                        f"⚡ Agent processing time: {result.agent_response.processing_time:.3f}s"
                    )

            else:
                print(f"❌ Routing failed: {result.error}")
                if result.agent_response:
                    print(
                        f"🆘 Fallback response: {result.agent_response.response[:200]}..."
                    )

        except Exception as e:
            print(f"💥 Error processing scenario: {e}")
            logger.error(f"Error in scenario {i}: {e}")

    # Demonstrate session-based routing with context
    print(f"\n🔄 Session-Based Context Demo")
    print("=" * 70)

    session_id = "advanced_demo_session"
    routing_agent.start_session(session_id)

    # Simulate a conversation flow
    conversation_flow = [
        {
            "input": "Hi, I'm looking for a new laptop for programming",
            "context": "Initial inquiry",
        },
        {
            "input": "What about gaming laptops specifically?",
            "context": "Follow-up with refinement",
        },
        {
            "input": "Actually, I'm having trouble with my current order",
            "context": "Context switch to support issue",
        },
        {"input": "Can you create a ticket for this?", "context": "Escalation request"},
        {
            "input": "Thanks, now back to those laptop recommendations",
            "context": "Return to original topic",
        },
    ]

    for i, turn in enumerate(conversation_flow, 1):
        print(f"\n💬 Turn {i}: {turn['context']}")
        print(f"Input: \"{turn['input']}\"")

        result = routing_agent.process_request(turn["input"], session_id=session_id)
        print(
            f"Routed to: {result.routing_decision.agent.value} (confidence: {result.routing_decision.confidence:.2f})"
        )

        # Show how context builds up
        session_info = routing_agent.get_session_info(session_id)
        if session_info:
            print(
                f"Session stats: {session_info['message_count']} messages, agents used: {session_info['agents_used']}"
            )

    # End session and show summary
    session_summary = routing_agent.end_session(session_id)
    print(f"\n📊 Final session summary: {session_summary}")

    # Demonstrate edge cases and error handling
    print(f"\n⚠️  Edge Cases and Error Handling")
    print("=" * 70)

    edge_cases = [
        {
            "name": "Empty Input",
            "input": "",
            "expected": "Should trigger fallback or clarification",
        },
        {
            "name": "Very Long Input",
            "input": "This is a very long message that goes on and on and on. " * 50,
            "expected": "Should handle gracefully despite length",
        },
        {
            "name": "Special Characters",
            "input": "Help with order #@$%^&*()_+ containing émojis 😊🤖💻 and ñoñ-ASCII çharacters",
            "expected": "Should handle special characters and emojis",
        },
        {
            "name": "Multiple Languages",
            "input": "Hello, I need help. Hola, necesito ayuda. Bonjour, j'ai besoin d'aide.",
            "expected": "Should handle mixed language input",
        },
    ]

    for edge_case in edge_cases:
        print(f"\n🧪 Edge Case: {edge_case['name']}")
        print(
            f"Input: \"{edge_case['input'][:100]}{'...' if len(edge_case['input']) > 100 else ''}\""
        )
        print(f"Expected: {edge_case['expected']}")

        try:
            result = routing_agent.process_request(edge_case["input"])
            if result.success:
                print(
                    f"✅ Handled successfully, routed to: {result.routing_decision.agent.value}"
                )
            else:
                print(f"⚠️  Handled with fallback: {result.error}")
        except Exception as e:
            print(f"❌ Exception occurred: {e}")

    # Performance stress test
    print(f"\n⚡ Performance Stress Test")
    print("=" * 70)

    stress_requests = [
        "I need help with my order",
        "Product recommendations please",
        "Technical issue with payment",
        "Create a support ticket",
        "Speak to a manager",
    ] * 5  # 25 total requests

    print(f"Processing {len(stress_requests)} requests...")

    start_time = time.time()
    successful_routes = 0
    failed_routes = 0

    for request in stress_requests:
        try:
            result = routing_agent.process_request(request)
            if result.success:
                successful_routes += 1
            else:
                failed_routes += 1
        except:
            failed_routes += 1

    total_time = time.time() - start_time

    print(f"📊 Stress test results:")
    print(f"   - Total requests: {len(stress_requests)}")
    print(f"   - Successful: {successful_routes}")
    print(f"   - Failed: {failed_routes}")
    print(f"   - Total time: {total_time:.2f}s")
    print(f"   - Average time per request: {total_time/len(stress_requests):.3f}s")
    print(f"   - Requests per second: {len(stress_requests)/total_time:.2f}")

    # Router configuration and statistics
    print(f"\n📋 Router Configuration & Statistics")
    print("=" * 70)

    available_agents = routing_agent.get_available_agents()
    print(f"Available agents: {len(available_agents)}")
    for agent in available_agents:
        print(f"   - {agent['name']}: {agent['description']}")
        print(
            f"     Keywords: {', '.join(agent['keywords'][:5])}{'...' if len(agent['keywords']) > 5 else ''}"
        )

    routing_stats = routing_agent.get_routing_statistics()
    print(f"\nRouting statistics: {routing_stats}")

    print(f"\n✅ Advanced routing examples completed!")
    print(
        "💡 This demonstrates the system's ability to handle complex, ambiguous, and edge-case scenarios."
    )


def demo_custom_routing_logic():
    """
    Demonstrate how to customize routing logic
    """
    print(f"\n🛠️  Custom Routing Logic Demo")
    print("=" * 70)

    # This would show how to:
    # 1. Add custom routing rules
    # 2. Modify confidence thresholds
    # 3. Add new agent types
    # 4. Implement custom fallback logic

    print("💡 This section would demonstrate customization capabilities:")
    print("   - Custom routing rules based on business logic")
    print("   - Dynamic confidence threshold adjustment")
    print("   - Integration with external systems")
    print("   - Custom agent implementations")


def demo_monitoring_and_analytics():
    """
    Demonstrate monitoring and analytics capabilities
    """
    print(f"\n📊 Monitoring & Analytics Demo")
    print("=" * 70)

    print("💡 In a production system, this would show:")
    print("   - Real-time routing performance metrics")
    print("   - Agent utilization statistics")
    print("   - Customer satisfaction correlation with routing accuracy")
    print("   - System health monitoring")
    print("   - A/B testing different routing strategies")


if __name__ == "__main__":
    main()
    demo_custom_routing_logic()
    demo_monitoring_and_analytics()
