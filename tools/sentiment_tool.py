"""
Sentiment analysis tool for customer conversations
"""

from typing import Dict, Any, Optional
import re
from enum import Enum


class SentimentLevel(str, Enum):
    """Sentiment levels"""

    VERY_POSITIVE = "very_positive"
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    VERY_NEGATIVE = "very_negative"


class UrgencyLevel(str, Enum):
    """Urgency levels"""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SentimentAnalyzer:
    """Tool for analyzing sentiment in customer conversations"""

    def __init__(self):
        self.positive_keywords = [
            "thank",
            "thanks",
            "great",
            "excellent",
            "amazing",
            "perfect",
            "love",
            "satisfied",
            "happy",
            "pleased",
            "wonderful",
            "fantastic",
        ]

        self.negative_keywords = [
            "hate",
            "terrible",
            "awful",
            "horrible",
            "disappointed",
            "angry",
            "frustrated",
            "upset",
            "annoyed",
            "worst",
            "broken",
            "failed",
        ]

        self.urgency_keywords = {
            "critical": [
                "urgent",
                "immediately",
                "asap",
                "emergency",
                "critical",
                "now",
            ],
            "high": ["soon", "quickly", "important", "needed", "priority"],
            "medium": ["when possible", "convenient", "later", "sometime"],
            "low": ["no rush", "whenever", "eventually", "casual"],
        }

    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Analyze sentiment of given text

        Args:
            text: Text to analyze

        Returns:
            Dictionary with sentiment analysis results
        """
        text_lower = text.lower()

        # Count positive and negative indicators
        positive_count = sum(1 for word in self.positive_keywords if word in text_lower)
        negative_count = sum(1 for word in self.negative_keywords if word in text_lower)

        # Calculate sentiment score (-1 to 1)
        total_sentiment_words = positive_count + negative_count
        if total_sentiment_words == 0:
            sentiment_score = 0.0
        else:
            sentiment_score = (positive_count - negative_count) / total_sentiment_words

        # Determine sentiment level
        if sentiment_score > 0.6:
            sentiment = SentimentLevel.VERY_POSITIVE
        elif sentiment_score > 0.2:
            sentiment = SentimentLevel.POSITIVE
        elif sentiment_score > -0.2:
            sentiment = SentimentLevel.NEUTRAL
        elif sentiment_score > -0.6:
            sentiment = SentimentLevel.NEGATIVE
        else:
            sentiment = SentimentLevel.VERY_NEGATIVE

        # Determine urgency
        urgency = self._analyze_urgency(text_lower)

        # Check for specific emotions
        emotions = self._detect_emotions(text_lower)

        return {
            "sentiment": sentiment.value,
            "sentiment_score": sentiment_score,
            "urgency": urgency.value,
            "emotions": emotions,
            "positive_indicators": positive_count,
            "negative_indicators": negative_count,
            "confidence": min(
                total_sentiment_words / 10, 1.0
            ),  # Confidence based on word count
        }

    def _analyze_urgency(self, text: str) -> UrgencyLevel:
        """Analyze urgency level from text"""
        for urgency_level, keywords in self.urgency_keywords.items():
            if any(keyword in text for keyword in keywords):
                return UrgencyLevel(urgency_level)

        # Default based on sentiment indicators
        if any(word in text for word in ["problem", "issue", "error", "broken"]):
            return UrgencyLevel.MEDIUM

        return UrgencyLevel.LOW

    def _detect_emotions(self, text: str) -> list:
        """Detect specific emotions in text"""
        emotion_patterns = {
            "frustration": ["frustrated", "annoying", "ridiculous", "stupid"],
            "anger": ["angry", "furious", "mad", "outraged"],
            "satisfaction": ["satisfied", "content", "pleased", "happy"],
            "disappointment": ["disappointed", "let down", "expected better"],
            "confusion": ["confused", "don't understand", "unclear", "what"],
            "appreciation": ["thank", "grateful", "appreciate", "awesome"],
        }

        detected_emotions = []
        for emotion, keywords in emotion_patterns.items():
            if any(keyword in text for keyword in keywords):
                detected_emotions.append(emotion)

        return detected_emotions

    def get_response_tone_recommendation(
        self, sentiment_analysis: Dict[str, Any]
    ) -> str:
        """
        Recommend appropriate response tone based on sentiment analysis

        Args:
            sentiment_analysis: Result from analyze_sentiment()

        Returns:
            Recommended response tone
        """
        sentiment = sentiment_analysis["sentiment"]
        urgency = sentiment_analysis["urgency"]
        emotions = sentiment_analysis["emotions"]

        if sentiment in [
            SentimentLevel.NEGATIVE.value,
            SentimentLevel.VERY_NEGATIVE.value,
        ]:
            if "anger" in emotions or "frustration" in emotions:
                return "empathetic_apologetic"
            else:
                return "supportive_helpful"
        elif sentiment in [
            SentimentLevel.POSITIVE.value,
            SentimentLevel.VERY_POSITIVE.value,
        ]:
            return "appreciative_professional"
        else:
            if urgency == UrgencyLevel.CRITICAL.value:
                return "urgent_professional"
            else:
                return "neutral_helpful"
