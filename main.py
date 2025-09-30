"""
Main application entry point for the LangChain Multi-Agent Routing System
"""

import sys
import os
import argparse

from agents.routing_agent import RoutingAgent
from utils.logger import setup_logger
from config.settings import config_manager


def interactive_demo():
    """Run interactive demo of the routing system"""
    print(" Welcome to the LangChain Multi-Agent Routing System!")
    print("Type your requests and see how they get routed to specialized agents.")
    print("Type 'quit' to exit, 'help' for commands, 'stats' for statistics.\n")

    try:
        routing_agent = RoutingAgent()
        session_id = "interactive_session"
        routing_agent.start_session(session_id)
    except Exception as e:
        print(f" Error initializing system: {e}")
        print(" Make sure your .env file contains a valid OPENAI_API_KEY")
        return

    request_count = 0

    while True:
        try:
            user_input = input("\n Your request: ").strip()

            if not user_input:
                continue
            if user_input.lower() == "quit":
                break
            elif user_input.lower() == "help":
                print_help()
                continue
            elif user_input.lower() == "stats":
                show_statistics(routing_agent)
                continue
            elif user_input.lower() == "agents":
                show_agents(routing_agent)
                continue

            request_count += 1
            print(f"\n Processing request #{request_count}...")

            result = routing_agent.process_request(user_input, session_id=session_id)

            print(
                f" Routed to: **{result.routing_decision.agent.value.upper()}** agent"
            )
            print(f" Confidence: {result.routing_decision.confidence:.2f}")
            print(f" Reasoning: {result.routing_decision.reasoning}")

            if result.routing_decision.extracted_entities:
                entities = result.routing_decision.extracted_entities
                non_null_entities = {
                    k: v for k, v in entities.model_dump().items() if v
                }
                if non_null_entities:
                    print(f"🔍 Entities: {non_null_entities}")

            print(f"\n Agent Response:")
            print("-" * 50)
            print(result.agent_response.response)
            print("-" * 50)

            if not result.success:
                print(f"  Warning: {result.error}")

        except KeyboardInterrupt:
            print("\n\n Goodbye!")
            break
        except Exception as e:
            print(f" Error: {e}")

    try:
        summary = routing_agent.end_session(session_id)
        print(f"\n Session Summary:")
        print(f"   - Requests processed: {summary.get('total_messages', 0)}")
        print(f"   - Session duration: {summary.get('duration', 0):.1f} seconds")
        print(f"   - Agents used: {summary.get('agents_used', [])}")
    except Exception as e:
        print(f" Could not generate session summary: {e}")


def print_help():
    print("\nAvailable Commands:")
    print("   - Type any request to see routing in action")
    print("   - 'help' - Show this help message")
    print("   - 'stats' - Show routing statistics")
    print("   - 'agents' - Show available agents")
    print("   - 'quit' - Exit the demo")
    print("\n Example requests:")
    print("   - 'I need product recommendations'")
    print("   - 'Create a ticket for my billing issue'")
    print("   - 'My payment failed with error 500'")
    print("   - 'I want to speak to a manager'")


def show_statistics(routing_agent):
    stats = routing_agent.get_routing_statistics()
    print(f"\n Routing Statistics:")
    print(f"   - Total requests: {stats.get('total_requests', 0)}")
    print(f"   - Success rate: {stats.get('success_rate', 0):.2%}")
    print(f"   - Average confidence: {stats.get('average_confidence', 0):.2f}")
    print(f"   - Agent usage: {stats.get('agent_usage', {})}")


def show_agents(routing_agent):
    agents = routing_agent.get_available_agents()
    print(f"\n Available Agents:")
    for agent in agents:
        print(f"   - **{agent['name'].upper()}**: {agent['description']}")
        print(f"     Keywords: {', '.join(agent['keywords'][:5])}...")


def run_batch_test():
    test_requests = [
        "I need product recommendations for electronics under $200",
        "Create a ticket for my damaged order",
        "Payment failed with error code 500, need immediate help",
        "I want to speak to a customer service representative",
        "Show me products similar to my last purchase",
        "My account is locked and I can't log in",
        "The website is not loading properly, getting errors",
        "I'm very dissatisfied with the service quality",
    ]

    print(" Running batch test with predefined requests...\n")

    try:
        routing_agent = RoutingAgent()
    except Exception as e:
        print(f" Error: {e}")
        return

    for i, request in enumerate(test_requests, 1):
        print(f"Test {i}: {request}")
        try:
            result = routing_agent.process_request(request)
            print(
                f"   → Routed to: {result.routing_decision.agent.value} "
                f"(confidence: {result.routing_decision.confidence:.2f})"
            )
            print(f"   → Success: {result.success}")
        except Exception as e:
            print(f"   → Error: {e}")
        print()

    show_statistics(routing_agent)


def main():
    parser = argparse.ArgumentParser(description="LangChain Multi-Agent Routing System")
    parser.add_argument(
        "--mode",
        choices=["interactive", "batch", "test"],
        default="interactive",
        help="Run mode",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose logging"
    )

    args = parser.parse_args()

    log_level = "DEBUG" if args.verbose else "INFO"
    logger = setup_logger("main", log_level)

    logger.info("Starting LangChain Multi-Agent Routing System")

    try:
        config = config_manager.openai_config
        if not config.get("api_key"):
            print(" Error: OPENAI_API_KEY not configured")
            print(" Please set your OpenAI API key in the .env file")
            return 1
    except Exception as e:
        print(f" Configuration error: {e}")
        return 1

    if args.mode == "interactive":
        interactive_demo()
    elif args.mode == "batch":
        run_batch_test()
    elif args.mode == "test":
        print(" Running system tests...")
        os.system("python -m pytest tests/ -v")

    logger.info("Application finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
