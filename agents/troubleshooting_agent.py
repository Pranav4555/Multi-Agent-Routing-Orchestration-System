"""
Troubleshooting agent for technical issue resolution
"""

from typing import Dict, Any,List
import json
from langchain.chains import LLMChain

from prompts.troubleshooting_prompt import TROUBLESHOOTING_PROMPT_TEMPLATE
from utils.logger import get_logger
from utils.helpers import timing_decorator

logger = get_logger(__name__)


class TroubleshootingAgent:
    """
    Agent specialized in technical troubleshooting and error analysis
    """

    def __init__(self, llm):
        self.llm = llm
        self.chain = LLMChain(llm=llm, prompt=TROUBLESHOOTING_PROMPT_TEMPLATE)
        self.agent_name = "troubleshooting"

        # Error code database (mock)
        self.error_codes = self._initialize_error_codes()

        logger.info("TroubleshootingAgent initialized")

    def _initialize_error_codes(self) -> Dict[str, Dict[str, Any]]:
        """Initialize common error codes and solutions"""
        return {
            "500": {
                "description": "Internal Server Error",
                "common_causes": [
                    "Server overload",
                    "Database connection issues",
                    "Application errors",
                ],
                "solutions": [
                    "Retry the request",
                    "Clear browser cache",
                    "Contact support if persists",
                ],
            },
            "404": {
                "description": "Not Found",
                "common_causes": ["Invalid URL", "Deleted resource", "Routing issues"],
                "solutions": [
                    "Check URL spelling",
                    "Navigate from main page",
                    "Contact support",
                ],
            },
            "403": {
                "description": "Forbidden",
                "common_causes": [
                    "Insufficient permissions",
                    "Account restrictions",
                    "Security blocks",
                ],
                "solutions": [
                    "Check account permissions",
                    "Contact administrator",
                    "Verify account status",
                ],
            },
            "payment_failed": {
                "description": "Payment Processing Failed",
                "common_causes": [
                    "Insufficient funds",
                    "Card declined",
                    "Network timeout",
                ],
                "solutions": [
                    "Check card balance",
                    "Try different payment method",
                    "Contact bank",
                ],
            },
        }

    @timing_decorator
    def execute(self, user_prompt: str, entities: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute troubleshooting agent logic

        Args:
            user_prompt: User's request
            entities: Extracted entities from the request

        Returns:
            Agent response with troubleshooting guidance
        """
        try:
            logger.info(
                f"TroubleshootingAgent executing for prompt: {user_prompt[:100]}"
            )

            # Analyze the technical issue
            issue_analysis = self._analyze_technical_issue(user_prompt, entities)

            # Get transaction details if transaction_id is provided
            transaction_details = {}
            if entities.get("transaction_id"):
                transaction_details = self._get_transaction_details(
                    entities["transaction_id"]
                )

            # Check for error patterns
            error_summary = self._get_error_summarization(user_prompt, issue_analysis)

            # Determine if alert is needed
            alert_info = self._assess_alert_requirements(issue_analysis, error_summary)

            # Generate LLM response with technical context
            entities_str = json.dumps(entities, indent=2)
            context = {
                "issue_analysis": issue_analysis,
                "transaction_details": transaction_details,
                "error_summary": error_summary,
                "alert_info": alert_info,
            }
            context_str = json.dumps(context, indent=2)

            enhanced_input = f"{user_prompt}\n\nTechnical Context: {context_str}"

            response = self.chain.run(input=enhanced_input, entities=entities_str)

            return {
                "agent": self.agent_name,
                "response": response,
                "entities_used": entities,
                "issue_analysis": issue_analysis,
                "transaction_details": transaction_details,
                "error_summary": error_summary,
                "alert_generated": alert_info,
                "success": True,
            }

        except Exception as e:
            logger.error(f"TroubleshootingAgent execution error: {str(e)}")
            return {
                "agent": self.agent_name,
                "response": "I'm experiencing technical difficulties analyzing your issue. Please try again or contact our technical support team directly for immediate assistance.",
                "entities_used": entities,
                "success": False,
                "error": str(e),
            }

    def _analyze_technical_issue(
        self, user_input: str, entities: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Analyze the technical issue from user input

        Args:
            user_input: User's description of the issue
            entities: Extracted entities

        Returns:
            Technical issue analysis
        """
        user_lower = user_input.lower()

        # Categorize the issue type
        issue_categories = {
            "payment": ["payment", "billing", "charge", "card", "transaction"],
            "authentication": [
                "login",
                "password",
                "access",
                "sign in",
                "authentication",
            ],
            "performance": ["slow", "loading", "timeout", "lag", "delay"],
            "functionality": ["not working", "broken", "error", "bug", "crash"],
            "network": ["connection", "network", "offline", "connectivity"],
            "data": ["missing", "lost", "corrupt", "sync", "backup"],
        }

        detected_categories = []
        for category, keywords in issue_categories.items():
            if any(keyword in user_lower for keyword in keywords):
                detected_categories.append(category)

        # Extract error codes or messages
        error_codes = self._extract_error_codes(user_input)

        # Assess severity
        severity = self._assess_issue_severity(user_lower, detected_categories)

        # Determine affected systems
        affected_systems = self._identify_affected_systems(user_lower, entities)

        return {
            "categories": detected_categories or ["general"],
            "primary_category": (
                detected_categories if detected_categories else "general"
            ),
            "error_codes": error_codes,
            "severity": severity,
            "affected_systems": affected_systems,
            "urgency": (
                "high"
                if severity == "critical"
                else "medium" if severity == "major" else "low"
            ),
        }

    def _get_transaction_details(self, transaction_id: str) -> Dict[str, Any]:
        """
        Get transaction details for analysis (mock implementation)

        Args:
            transaction_id: Transaction identifier

        Returns:
            Transaction details
        """
        # Mock transaction details - in production, query actual database
        return {
            "transaction_id": transaction_id,
            "status": "failed",
            "error_code": "payment_timeout",
            "amount": "$99.99",
            "timestamp": "2025-09-27 17:30:00",
            "payment_method": "Credit Card ending in 1234",
            "gateway_response": "Transaction timeout after 30 seconds",
        }

    def _get_error_summarization(
        self, user_input: str, issue_analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Summarize error patterns and provide insights

        Args:
            user_input: User's input
            issue_analysis: Issue analysis results

        Returns:
            Error summarization
        """
        error_codes = issue_analysis.get("error_codes", [])
        primary_category = issue_analysis.get("primary_category", "general")

        # Get error code information
        error_details = {}
        for code in error_codes:
            if code in self.error_codes:
                error_details[code] = self.error_codes[code]

        # Generate resolution steps
        resolution_steps = self._generate_resolution_steps(
            primary_category, error_codes
        )

        return {
            "error_codes_found": error_codes,
            "error_details": error_details,
            "pattern_analysis": f"Issue appears to be related to {primary_category} functionality",
            "resolution_steps": resolution_steps,
            "estimated_resolution_time": self._estimate_resolution_time(
                issue_analysis["severity"]
            ),
        }

    def _assess_alert_requirements(
        self, issue_analysis: Dict[str, Any], error_summary: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Assess if technical alerts need to be generated

        Args:
            issue_analysis: Issue analysis results
            error_summary: Error summarization results

        Returns:
            Alert information
        """
        severity = issue_analysis.get("severity", "minor")
        primary_category = issue_analysis.get("primary_category", "general")

        alert_needed = False
        alert_level = "info"

        # Determine if alert is needed
        if severity == "critical":
            alert_needed = True
            alert_level = "critical"
        elif severity == "major" and primary_category in ["payment", "authentication"]:
            alert_needed = True
            alert_level = "high"
        elif len(issue_analysis.get("error_codes", [])) > 0:
            alert_needed = True
            alert_level = "medium"

        alert_info = {
            "alert_needed": alert_needed,
            "alert_level": alert_level,
            "message": f"{severity.title()} {primary_category} issue detected",
            "escalation_required": severity in ["critical", "major"],
        }

        if alert_needed:
            logger.warning(f"Technical alert generated: {alert_info}")

        return alert_info

    def _extract_error_codes(self, text: str) -> List[str]:
        """Extract error codes from user input"""
        import re

        # Common error code patterns
        patterns = [
            r"\b\d{3}\b",  # HTTP status codes (e.g., 404, 500)
            r"error\s*[:]\s*(\w+)",  # Error: CODE
            r"code\s*[:]\s*(\w+)",  # Code: ERROR
            r"\b[A-Z]+_[A-Z]+\b",  # PAYMENT_FAILED style
        ]

        found_codes = []
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            found_codes.extend(matches)

        return list(set(found_codes))  # Remove duplicates

    def _assess_issue_severity(self, user_input: str, categories: List[str]) -> str:
        """Assess severity of the issue"""
        high_severity_keywords = [
            "critical",
            "urgent",
            "emergency",
            "down",
            "completely broken",
            "can't access",
        ]
        medium_severity_keywords = [
            "error",
            "problem",
            "issue",
            "not working",
            "failed",
        ]

        if any(keyword in user_input for keyword in high_severity_keywords):
            return "critical"
        elif "payment" in categories or "authentication" in categories:
            return "major"
        elif any(keyword in user_input for keyword in medium_severity_keywords):
            return "minor"
        else:
            return "trivial"

    def _identify_affected_systems(
        self, user_input: str, entities: Dict[str, Any]
    ) -> List[str]:
        """Identify which systems are affected"""
        system_keywords = {
            "payment_gateway": ["payment", "billing", "charge", "transaction"],
            "authentication": ["login", "password", "access", "account"],
            "database": ["data", "save", "load", "sync"],
            "api": ["connection", "api", "service", "integration"],
            "frontend": ["page", "website", "display", "ui", "interface"],
        }

        affected = []
        for system, keywords in system_keywords.items():
            if any(keyword in user_input for keyword in keywords):
                affected.append(system)

        return affected or ["unknown"]

    def _generate_resolution_steps(
        self, category: str, error_codes: List[str]
    ) -> List[str]:
        """Generate resolution steps based on category and error codes"""
        base_steps = {
            "payment": [
                "Verify payment method details",
                "Check account balance/credit limit",
                "Try alternative payment method",
                "Clear browser cache and cookies",
                "Contact bank if issues persist",
            ],
            "authentication": [
                "Verify username/email address",
                "Reset password if needed",
                "Clear browser cookies",
                "Try incognito/private browsing mode",
                "Contact support for account unlock",
            ],
            "performance": [
                "Refresh the page",
                "Clear browser cache",
                "Check internet connection",
                "Try different browser",
                "Restart the application",
            ],
            "functionality": [
                "Refresh/reload the page",
                "Clear browser cache and cookies",
                "Disable browser extensions temporarily",
                "Try different browser or device",
                "Contact technical support",
            ],
        }

        steps = base_steps.get(
            category,
            [
                "Refresh the page",
                "Clear browser cache",
                "Try again in a few minutes",
                "Contact support if issue persists",
            ],
        )

        # Add specific steps for error codes
        for code in error_codes:
            if code in self.error_codes:
                steps.extend(self.error_codes[code]["solutions"])

        return list(set(steps))  # Remove duplicates

    def _estimate_resolution_time(self, severity: str) -> str:
        """Estimate resolution time based on severity"""
        time_estimates = {
            "critical": "1-2 hours",
            "major": "2-4 hours",
            "minor": "4-8 hours",
            "trivial": "1-2 business days",
        }
        return time_estimates.get(severity, "4-8 hours")
