"""
Conversation summarization tool for creating ticket summaries
"""

from typing import Dict, Any, List, Optional
import re
from datetime import datetime


class ConversationSummarizer:
    """Tool for summarizing conversations and creating structured summaries"""

    def __init__(self):
        self.issue_categories = {
            "technical": ["error", "bug", "crash", "broken", "not working", "failed"],
            "billing": ["payment", "charge", "billing", "refund", "invoice"],
            "shipping": ["delivery", "shipping", "tracking", "package"],
            "account": ["login", "password", "access", "account", "profile"],
            "product": ["defective", "damaged", "quality", "wrong item"],
            "general": ["question", "inquiry", "information", "help"],
        }

    def summarize_conversation(
        self, conversation: str, max_summary_length: int = 200
    ) -> Dict[str, Any]:
        """
        Create a structured summary of a customer conversation

        Args:
            conversation: Full conversation text
            max_summary_length: Maximum length of summary

        Returns:
            Dictionary with structured summary
        """
        # Extract key information
        issue_category = self._categorize_issue(conversation)
        key_points = self._extract_key_points(conversation)
        urgency = self._assess_urgency(conversation)

        # Create concise summary
        summary = self._create_summary(conversation, key_points, max_summary_length)

        # Extract action items
        action_items = self._extract_action_items(conversation)

        return {
            "summary": summary,
            "category": issue_category,
            "key_points": key_points,
            "urgency": urgency,
            "action_items": action_items,
            "created_at": datetime.now().isoformat(),
            "conversation_length": len(conversation.split()),
            "estimated_resolution_time": self._estimate_resolution_time(
                issue_category, urgency
            ),
        }

    def create_ticket_summary(
        self, conversation: str, customer_info: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Create a comprehensive ticket summary with all relevant details

        Args:
            conversation: Customer conversation text
            customer_info: Optional customer information

        Returns:
            Complete ticket summary structure
        """
        # Get conversation summary
        conv_summary = self.summarize_conversation(conversation)

        # Generate ticket ID
        ticket_id = self._generate_ticket_id()

        # Create ticket structure
        ticket = {
            "ticket_id": ticket_id,
            "created_at": datetime.now().isoformat(),
            "status": "open",
            "priority": self._determine_priority(
                conv_summary["urgency"], conv_summary["category"]
            ),
            "category": conv_summary["category"],
            "summary": conv_summary["summary"],
            "description": (
                conversation[:500] + "..." if len(conversation) > 500 else conversation
            ),
            "key_points": conv_summary["key_points"],
            "action_items": conv_summary["action_items"],
            "estimated_resolution": conv_summary["estimated_resolution_time"],
            "assigned_department": self._get_department_for_category(
                conv_summary["category"]
            ),
            "customer_info": customer_info or {},
            "tags": self._generate_tags(conversation, conv_summary["category"]),
        }

        return ticket

    def _categorize_issue(self, text: str) -> str:
        """Categorize the issue based on keywords"""
        text_lower = text.lower()

        category_scores = {}
        for category, keywords in self.issue_categories.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            if score > 0:
                category_scores[category] = score

        if category_scores:
            return max(category_scores, key=category_scores.get)
        else:
            return "general"

    def _extract_key_points(self, text: str) -> List[str]:
        """Extract key points from conversation"""
        sentences = re.split(r"[.!?]+", text)
        key_sentences = []

        # Look for sentences with important keywords
        important_keywords = [
            "problem",
            "issue",
            "error",
            "need",
            "want",
            "can't",
            "won't",
            "broken",
            "failed",
            "help",
            "support",
            "fix",
            "resolve",
        ]

        for sentence in sentences[:10]:  # Limit to first 10 sentences
            sentence = sentence.strip()
            if len(sentence) > 10:  # Filter out very short sentences
                if any(keyword in sentence.lower() for keyword in important_keywords):
                    key_sentences.append(sentence)

        return key_sentences[:3]  # Return top 3 key points

    def _assess_urgency(self, text: str) -> str:
        """Assess urgency level of the issue"""
        text_lower = text.lower()

        high_urgency_keywords = [
            "urgent",
            "immediately",
            "asap",
            "critical",
            "emergency",
            "now",
            "can't work",
        ]
        medium_urgency_keywords = ["soon", "important", "need", "problem", "issue"]

        if any(keyword in text_lower for keyword in high_urgency_keywords):
            return "high"
        elif any(keyword in text_lower for keyword in medium_urgency_keywords):
            return "medium"
        else:
            return "low"

    def _create_summary(
        self, conversation: str, key_points: List[str], max_length: int
    ) -> str:
        """Create a concise summary of the conversation"""
        if not key_points:
            # Fallback to first sentence if no key points found
            first_sentence = conversation.split(".")[0]
            return (
                first_sentence[:max_length] + "..."
                if len(first_sentence) > max_length
                else first_sentence
            )

        # Combine key points into summary
        summary = " ".join(key_points)

        # Truncate if too long
        if len(summary) > max_length:
            summary = summary[: max_length - 3] + "..."

        return summary

    def _extract_action_items(self, text: str) -> List[str]:
        """Extract action items from conversation"""
        action_keywords = [
            "need to",
            "should",
            "must",
            "have to",
            "will",
            "going to",
            "please",
            "can you",
            "would you",
            "fix",
            "resolve",
            "help",
        ]

        sentences = re.split(r"[.!?]+", text)
        action_items = []

        for sentence in sentences:
            sentence = sentence.strip()
            if any(keyword in sentence.lower() for keyword in action_keywords):
                if len(sentence) > 10 and len(sentence) < 100:
                    action_items.append(sentence)

        return action_items[:3]  # Return top 3 action items

    def _estimate_resolution_time(self, category: str, urgency: str) -> str:
        """Estimate resolution time based on category and urgency"""
        time_matrix = {
            ("technical", "high"): "2-4 hours",
            ("technical", "medium"): "1-2 business days",
            ("technical", "low"): "2-3 business days",
            ("billing", "high"): "1-2 hours",
            ("billing", "medium"): "4-8 hours",
            ("billing", "low"): "1 business day",
            ("shipping", "high"): "4-8 hours",
            ("shipping", "medium"): "1-2 business days",
            ("shipping", "low"): "2-3 business days",
            ("account", "high"): "1-2 hours",
            ("account", "medium"): "4-8 hours",
            ("account", "low"): "1 business day",
            ("product", "high"): "1-2 business days",
            ("product", "medium"): "2-3 business days",
            ("product", "low"): "3-5 business days",
            ("general", "high"): "2-4 hours",
            ("general", "medium"): "1 business day",
            ("general", "low"): "1-2 business days",
        }

        return time_matrix.get((category, urgency), "1-2 business days")

    def _determine_priority(self, urgency: str, category: str) -> str:
        """Determine ticket priority based on urgency and category"""
        if urgency == "high":
            return "high"
        elif urgency == "medium" and category in ["billing", "account"]:
            return "medium"
        elif urgency == "medium":
            return "medium"
        else:
            return "low"

    def _get_department_for_category(self, category: str) -> str:
        """Get appropriate department for issue category"""
        department_mapping = {
            "technical": "Technical Support",
            "billing": "Billing Department",
            "shipping": "Logistics",
            "account": "Customer Account Services",
            "product": "Product Quality",
            "general": "General Support",
        }
        return department_mapping.get(category, "General Support")

    def _generate_tags(self, conversation: str, category: str) -> List[str]:
        """Generate relevant tags for the ticket"""
        tags = [category]

        # Add specific tags based on content
        tag_keywords = {
            "refund": ["refund", "money back", "return"],
            "bug": ["bug", "error", "crash", "broken"],
            "feature_request": ["feature", "add", "new", "enhancement"],
            "complaint": ["disappointed", "unhappy", "terrible", "awful"],
            "compliment": ["great", "excellent", "amazing", "love"],
        }

        conversation_lower = conversation.lower()
        for tag, keywords in tag_keywords.items():
            if any(keyword in conversation_lower for keyword in keywords):
                tags.append(tag)

        return list(set(tags))  # Remove duplicates

    def _generate_ticket_id(self) -> str:
        """Generate a unique ticket ID"""
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        return f"TKT-{timestamp}"
