"""
Unit tests for tool implementations
"""

import pytest
from tools import SentimentAnalyzer, ConversationSummarizer, ProductRecommendationEngine


class TestSentimentAnalyzer:
    """Test cases for SentimentAnalyzer"""

    @pytest.fixture
    def analyzer(self):
        return SentimentAnalyzer()

    def test_positive_sentiment(self, analyzer):
        """Test positive sentiment detection"""
        result = analyzer.analyze_sentiment(
            "This is amazing! I love it so much. Thank you!"
        )

        assert result["sentiment"] in ["positive", "very_positive"]
        assert result["positive_indicators"] > 0

    def test_negative_sentiment(self, analyzer):
        """Test negative sentiment detection"""
        result = analyzer.analyze_sentiment(
            "This is terrible. I hate it and I'm very disappointed."
        )

        assert result["sentiment"] in ["negative", "very_negative"]
        assert result["negative_indicators"] > 0

    def test_urgency_detection(self, analyzer):
        """Test urgency level detection"""
        urgent_result = analyzer.analyze_sentiment(
            "This is urgent! I need help immediately!"
        )
        normal_result = analyzer.analyze_sentiment(
            "I have a question when you have time."
        )

        assert urgent_result["urgency"] in ["critical", "high"]
        assert normal_result["urgency"] in ["low", "medium"]

    def test_response_tone_recommendation(self, analyzer):
        """Test response tone recommendations"""
        negative_sentiment = {
            "sentiment": "very_negative",
            "urgency": "high",
            "emotions": ["anger"],
        }
        positive_sentiment = {
            "sentiment": "positive",
            "urgency": "low",
            "emotions": ["satisfaction"],
        }

        negative_tone = analyzer.get_response_tone_recommendation(negative_sentiment)
        positive_tone = analyzer.get_response_tone_recommendation(positive_sentiment)

        assert "empathetic" in negative_tone or "apologetic" in negative_tone
        assert "appreciative" in positive_tone or "professional" in positive_tone


class TestConversationSummarizer:
    """Test cases for ConversationSummarizer"""

    @pytest.fixture
    def summarizer(self):
        return ConversationSummarizer()

    def test_summarize_conversation(self, summarizer):
        """Test conversation summarization"""
        conversation = "I have a problem with my order. The item was damaged when it arrived and I need a replacement. This is very frustrating."

        result = summarizer.summarize_conversation(conversation)

        assert "summary" in result
        assert "category" in result
        assert "urgency" in result
        assert result["category"] in ["product", "shipping", "general"]

    def test_create_ticket_summary(self, summarizer):
        """Test ticket summary creation"""
        conversation = "My payment failed during checkout with error code 500. I tried multiple times but it keeps failing."

        result = summarizer.create_ticket_summary(conversation)

        assert "ticket_id" in result
        assert "priority" in result
        assert "category" in result
        assert "estimated_resolution" in result
        assert result["ticket_id"].startswith("TKT-")

    def test_issue_categorization(self, summarizer):
        """Test issue category detection"""
        technical_issue = "The website keeps crashing and I get error messages"
        billing_issue = "I was charged twice for the same order"

        tech_result = summarizer.summarize_conversation(technical_issue)
        billing_result = summarizer.summarize_conversation(billing_issue)

        assert tech_result["category"] == "technical"
        assert billing_result["category"] == "billing"


class TestProductRecommendationEngine:
    """Test cases for ProductRecommendationEngine"""

    @pytest.fixture
    def engine(self):
        return ProductRecommendationEngine()

    def test_get_previous_orders(self, engine):
        """Test order history retrieval"""
        result = engine.get_previous_orders("CUST123")

        assert "customer_id" in result
        assert "orders" in result
        assert "total_orders" in result
        assert result["customer_id"] == "CUST123"
        assert len(result["orders"]) > 0

    def test_assess_orders(self, engine):
        """Test order pattern assessment"""
        mock_history = {
            "orders": [
                {"category": "electronics", "total": 100},
                {"category": "electronics", "total": 150},
                {"category": "clothing", "total": 50},
            ],
            "order_value_total": 300,
        }

        result = engine.assess_orders(mock_history)

        assert "customer_type" in result
        assert "favorite_categories" in result
        assert "average_order_value" in result
        assert result["average_order_value"] == 100.0

    def test_recommend_products(self, engine):
        """Test final product recommendations"""
        mock_probabilistic = {
            "products": [
                {
                    "product_id": "PROD001",
                    "product": {
                        "name": "Test Product",
                        "category": "electronics",
                        "price": 99.99,
                        "rating": 4.5,
                    },
                    "probability": 0.8,
                    "confidence": "high",
                    "factors": {
                        "base_match": 0.7,
                        "rating_boost": 0.1,
                        "price_factor": 0.0,
                    },
                }
            ],
            "recommendation_confidence": "high",
        }

        result = engine.recommend_products(mock_probabilistic, max_recommendations=3)

        assert "recommendations" in result
        assert "total_recommendations" in result
        assert len(result["recommendations"]) > 0
        assert result["recommendations"]["rank"] == 1


if __name__ == "__main__":
    pytest.main([__file__])
