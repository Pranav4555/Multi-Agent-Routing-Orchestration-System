"""
Helper utility functions for the routing agent system
"""

import re
import time
from typing import Dict, Any, List, Optional
from functools import wraps
from models.schemas import ExtractedEntities


def extract_entities(text: str) -> ExtractedEntities:
    """
    Extract entities from user input text using regex patterns

    Args:
        text: Input text to analyze

    Returns:
        ExtractedEntities object with found entities
    """
    entities = ExtractedEntities()

    # Define regex patterns for different entity types
    patterns = {
        "customer_id": r"(?:customer|user|account)[\s\-_]?(?:id|number)?:?\s*([A-Za-z0-9]+)",
        "order_id": r"(?:order|purchase)[\s\-_]?(?:id|number)?:?\s*([A-Za-z0-9]+)",
        "product_id": r"(?:product|item)[\s\-_]?(?:id|number)?:?\s*([A-Za-z0-9]+)",
        "ticket_id": r"(?:ticket|issue)[\s\-_]?(?:id|number)?:?\s*([A-Za-z0-9]+)",
        "transaction_id": r"(?:transaction|payment)[\s\-_]?(?:id|number)?:?\s*([A-Za-z0-9]+)",
    }

    # Extract entities using patterns
    for entity_type, pattern in patterns.items():
        match = re.search(pattern, text.lower())
        if match:
            setattr(entities, entity_type, match.group(1))

    # Extract issue type from common keywords
    issue_keywords = {
        "payment": ["payment", "billing", "charge", "refund"],
        "technical": ["error", "bug", "crash", "broken", "not working"],
        "shipping": ["delivery", "shipping", "tracking", "arrived"],
        "account": ["login", "password", "access", "account"],
        "product": ["defective", "damaged", "quality", "broken item"],
    }

    for issue_type, keywords in issue_keywords.items():
        if any(keyword in text.lower() for keyword in keywords):
            entities.issue_type = issue_type
            break

    return entities


def calculate_confidence(
    keywords: List[str], text: str, base_confidence: float = 0.5
) -> float:
    """
    Calculate confidence score based on keyword matching

    Args:
        keywords: List of keywords to match against
        text: Input text to analyze
        base_confidence: Base confidence level

    Returns:
        Confidence score between 0.0 and 1.0
    """
    text_lower = text.lower()
    matches = sum(1 for keyword in keywords if keyword.lower() in text_lower)

    if matches == 0:
        return 0.0

    # Calculate confidence based on keyword matches
    keyword_confidence = min(matches / len(keywords) * 2, 1.0)  # Cap at 1.0

    # Combine with base confidence
    final_confidence = (base_confidence + keyword_confidence) / 2

    return min(final_confidence, 1.0)


def timing_decorator(func):
    """
    Decorator to measure function execution time
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()

        # Add timing to result if it's a dictionary
        if isinstance(result, dict) and "processing_time" not in result:
            result["processing_time"] = end_time - start_time

        return result

    return wrapper


def validate_agent_name(agent_name: str) -> bool:
    """
    Validate if agent name is supported

    Args:
        agent_name: Name of the agent to validate

    Returns:
        True if valid agent name, False otherwise
    """
    valid_agents = ["profiling", "ticketing", "troubleshooting", "customer_care"]
    return agent_name in valid_agents


def sanitize_input(text: str) -> str:
    """
    Sanitize user input by removing potentially harmful content

    Args:
        text: Input text to sanitize

    Returns:
        Sanitized text
    """
    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text.strip())

    # Remove potentially harmful patterns (basic implementation)
    # In production, consider using more sophisticated sanitization
    harmful_patterns = [
        r"<script.*?</script>",
        r"javascript:",
        r"on\w+\s*=",
    ]

    for pattern in harmful_patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    return text


def format_response(response: str, max_length: int = 1000) -> str:
    """
    Format and truncate response if needed

    Args:
        response: Response text to format
        max_length: Maximum allowed length

    Returns:
        Formatted response
    """
    if len(response) <= max_length:
        return response

    # Truncate and add ellipsis
    return response[: max_length - 3] + "..."
