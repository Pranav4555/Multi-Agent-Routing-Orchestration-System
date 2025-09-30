"""
Product recommendation and analysis tool
"""

from typing import Dict, Any, List, Optional
import random
from datetime import datetime, timedelta


class ProductRecommendationEngine:
    """Tool for product recommendations and analysis"""

    def __init__(self):
        # Mock product database
        self.products = self._initialize_product_database()
        self.categories = [
            "electronics",
            "clothing",
            "home",
            "books",
            "sports",
            "beauty",
        ]

    def _initialize_product_database(self) -> Dict[str, Dict]:
        """Initialize mock product database"""
        return {
            "PROD001": {
                "name": "Wireless Headphones",
                "category": "electronics",
                "price": 129.99,
                "rating": 4.5,
            },
            "PROD002": {
                "name": "Cotton T-Shirt",
                "category": "clothing",
                "price": 24.99,
                "rating": 4.2,
            },
            "PROD003": {
                "name": "Coffee Maker",
                "category": "home",
                "price": 89.99,
                "rating": 4.7,
            },
            "PROD004": {
                "name": "Python Programming Book",
                "category": "books",
                "price": 39.99,
                "rating": 4.8,
            },
            "PROD005": {
                "name": "Yoga Mat",
                "category": "sports",
                "price": 34.99,
                "rating": 4.3,
            },
            "PROD006": {
                "name": "Face Moisturizer",
                "category": "beauty",
                "price": 22.99,
                "rating": 4.4,
            },
            "PROD007": {
                "name": "Bluetooth Speaker",
                "category": "electronics",
                "price": 79.99,
                "rating": 4.6,
            },
            "PROD008": {
                "name": "Denim Jeans",
                "category": "clothing",
                "price": 59.99,
                "rating": 4.1,
            },
            "PROD009": {
                "name": "Table Lamp",
                "category": "home",
                "price": 45.99,
                "rating": 4.0,
            },
            "PROD010": {
                "name": "Running Shoes",
                "category": "sports",
                "price": 119.99,
                "rating": 4.5,
            },
        }

    def get_previous_orders(self, customer_id: str) -> Dict[str, Any]:
        """
        Simulate retrieving customer's previous orders

        Args:
            customer_id: Customer identifier

        Returns:
            Dictionary with order history
        """
        # Mock order history - in production this would query actual database
        mock_orders = [
            {
                "order_id": f"ORD{random.randint(1000, 9999)}",
                "date": (
                    datetime.now() - timedelta(days=random.randint(1, 180))
                ).isoformat(),
                "product_id": random.choice(list(self.products.keys())),
                "quantity": random.randint(1, 3),
                "total": round(random.uniform(20, 200), 2),
            }
            for _ in range(random.randint(3, 8))
        ]

        # Add product details to orders
        for order in mock_orders:
            product_id = order["product_id"]
            if product_id in self.products:
                order["product_name"] = self.products[product_id]["name"]
                order["category"] = self.products[product_id]["category"]

        return {
            "customer_id": customer_id,
            "total_orders": len(mock_orders),
            "orders": mock_orders,
            "order_value_total": sum(order["total"] for order in mock_orders),
            "favorite_categories": self._analyze_favorite_categories(mock_orders),
        }

    def assess_orders(self, order_history: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze customer's order patterns and preferences

        Args:
            order_history: Customer's order history

        Returns:
            Analysis of ordering patterns
        """
        orders = order_history.get("orders", [])

        if not orders:
            return {"analysis": "No order history available"}

        # Calculate metrics
        avg_order_value = order_history["order_value_total"] / len(orders)

        # Analyze categories
        category_counts = {}
        for order in orders:
            category = order.get("category", "unknown")
            category_counts[category] = category_counts.get(category, 0) + 1

        # Analyze purchase frequency
        order_dates = [datetime.fromisoformat(order["date"]) for order in orders]
        order_dates.sort()

        if len(order_dates) > 1:
            days_between_orders = [
                (order_dates[i] - order_dates[i - 1]).days
                for i in range(1, len(order_dates))
            ]
            avg_days_between_orders = sum(days_between_orders) / len(
                days_between_orders
            )
        else:
            avg_days_between_orders = None

        # Determine customer type
        customer_type = self._determine_customer_type(
            avg_order_value, len(orders), avg_days_between_orders
        )

        return {
            "total_orders": len(orders),
            "average_order_value": round(avg_order_value, 2),
            "total_spent": order_history["order_value_total"],
            "favorite_categories": category_counts,
            "top_category": (
                max(category_counts, key=category_counts.get)
                if category_counts
                else None
            ),
            "customer_type": customer_type,
            "purchase_frequency": avg_days_between_orders,
            "recommendations": self._generate_behavior_based_recommendations(
                category_counts, customer_type
            ),
        }

    def compare_with_current_products(
        self, customer_profile: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Compare customer preferences with current product catalog

        Args:
            customer_profile: Customer analysis from assess_orders

        Returns:
            Product comparison and matching results
        """
        favorite_categories = customer_profile.get("favorite_categories", {})
        customer_type = customer_profile.get("customer_type", "regular")
        avg_order_value = customer_profile.get("average_order_value", 50)

        # Find matching products
        matching_products = []
        for product_id, product in self.products.items():
            match_score = self._calculate_match_score(
                product, favorite_categories, customer_type, avg_order_value
            )
            if match_score > 0.3:  # Threshold for relevance
                matching_products.append(
                    {
                        "product_id": product_id,
                        "product": product,
                        "match_score": match_score,
                    }
                )

        # Sort by match score
        matching_products.sort(key=lambda x: x["match_score"], reverse=True)

        return {
            "total_catalog_products": len(self.products),
            "matching_products": len(matching_products),
            "top_matches": matching_products[:10],
            "coverage_by_category": self._analyze_category_coverage(
                favorite_categories
            ),
            "price_compatibility": self._analyze_price_compatibility(
                matching_products, avg_order_value
            ),
        }

    def get_probabilistic_products(
        self, comparison_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generate probability scores for product recommendations

        Args:
            comparison_results: Results from compare_with_current_products

        Returns:
            Products with probability scores
        """
        top_matches = comparison_results.get("top_matches", [])

        probabilistic_products = []
        for match in top_matches:
            # Convert match score to probability
            base_probability = match["match_score"]

            # Add randomness and other factors
            rating_boost = (
                match["product"]["rating"] - 3.0
            ) * 0.1  # Rating above 3 gives boost
            price_factor = self._calculate_price_probability_factor(
                match["product"]["price"]
            )

            final_probability = min(base_probability + rating_boost + price_factor, 1.0)

            probabilistic_products.append(
                {
                    "product_id": match["product_id"],
                    "product": match["product"],
                    "probability": round(final_probability, 3),
                    "confidence": (
                        "high"
                        if final_probability > 0.7
                        else "medium" if final_probability > 0.4 else "low"
                    ),
                    "factors": {
                        "base_match": round(base_probability, 3),
                        "rating_boost": round(rating_boost, 3),
                        "price_factor": round(price_factor, 3),
                    },
                }
            )

        return {
            "total_products_analyzed": len(probabilistic_products),
            "high_probability_products": len(
                [p for p in probabilistic_products if p["probability"] > 0.7]
            ),
            "products": probabilistic_products,
            "recommendation_confidence": self._calculate_overall_confidence(
                probabilistic_products
            ),
        }

    def recommend_products(
        self, probabilistic_results: Dict[str, Any], max_recommendations: int = 5
    ) -> Dict[str, Any]:
        """
        Generate final product recommendations

        Args:
            probabilistic_results: Results from get_probabilistic_products
            max_recommendations: Maximum number of recommendations

        Returns:
            Final product recommendations with explanations
        """
        products = probabilistic_results.get("products", [])

        # Sort by probability and take top recommendations
        top_recommendations = sorted(
            products, key=lambda x: x["probability"], reverse=True
        )[:max_recommendations]

        recommendations = []
        for i, product_data in enumerate(top_recommendations):
            recommendation = {
                "rank": i + 1,
                "product_id": product_data["product_id"],
                "product_name": product_data["product"]["name"],
                "category": product_data["product"]["category"],
                "price": product_data["product"]["price"],
                "rating": product_data["product"]["rating"],
                "probability": product_data["probability"],
                "confidence": product_data["confidence"],
                "reason": self._generate_recommendation_reason(product_data),
                "expected_satisfaction": self._calculate_satisfaction_score(
                    product_data
                ),
            }
            recommendations.append(recommendation)

        return {
            "total_recommendations": len(recommendations),
            "recommendations": recommendations,
            "overall_confidence": probabilistic_results.get(
                "recommendation_confidence", "medium"
            ),
            "personalization_level": self._assess_personalization_level(
                recommendations
            ),
            "next_review_date": (datetime.now() + timedelta(days=30)).isoformat(),
        }

    def _analyze_favorite_categories(self, orders: List[Dict]) -> Dict[str, int]:
        """Analyze favorite categories from order history"""
        categories = {}
        for order in orders:
            category = order.get("category", "unknown")
            categories[category] = categories.get(category, 0) + 1
        return categories

    def _determine_customer_type(
        self, avg_order_value: float, order_count: int, frequency: Optional[float]
    ) -> str:
        """Determine customer type based on behavior"""
        if avg_order_value > 100 and order_count > 10:
            return "premium"
        elif frequency and frequency < 30 and order_count > 5:
            return "frequent"
        elif avg_order_value < 30:
            return "budget_conscious"
        else:
            return "regular"

    def _generate_behavior_based_recommendations(
        self, categories: Dict[str, int], customer_type: str
    ) -> List[str]:
        """Generate recommendations based on behavior"""
        recommendations = []

        if customer_type == "premium":
            recommendations.append("Focus on high-quality, premium products")
        elif customer_type == "budget_conscious":
            recommendations.append("Emphasize value and deals")
        elif customer_type == "frequent":
            recommendations.append("Suggest subscription or bulk purchase options")

        top_category = max(categories, key=categories.get) if categories else None
        if top_category:
            recommendations.append(f"Prioritize {top_category} category products")

        return recommendations

    def _calculate_match_score(
        self,
        product: Dict,
        favorite_categories: Dict,
        customer_type: str,
        avg_order_value: float,
    ) -> float:
        """Calculate how well a product matches customer preferences"""
        score = 0.0

        # Category matching
        category = product["category"]
        if category in favorite_categories:
            category_frequency = favorite_categories[category]
            total_orders = sum(favorite_categories.values())
            category_score = category_frequency / total_orders
            score += category_score * 0.5

        # Price matching
        price = product["price"]
        if customer_type == "premium" and price > 80:
            score += 0.2
        elif customer_type == "budget_conscious" and price < 50:
            score += 0.2
        elif abs(price - avg_order_value) < avg_order_value * 0.3:
            score += 0.15

        # Rating boost
        rating = product["rating"]
        if rating >= 4.5:
            score += 0.1
        elif rating >= 4.0:
            score += 0.05

        return min(score, 1.0)

    def _analyze_category_coverage(
        self, favorite_categories: Dict[str, int]
    ) -> Dict[str, Any]:
        """Analyze how well current catalog covers customer preferences"""
        coverage = {}
        for category in favorite_categories.keys():
            category_products = [
                p for p in self.products.values() if p["category"] == category
            ]
            coverage[category] = {
                "available_products": len(category_products),
                "coverage_score": min(
                    len(category_products) / 5, 1.0
                ),  # Assume 5 products = full coverage
            }
        return coverage

    def _analyze_price_compatibility(
        self, matching_products: List[Dict], avg_order_value: float
    ) -> Dict[str, Any]:
        """Analyze price compatibility with customer's spending habits"""
        if not matching_products:
            return {"compatibility": "no_data"}

        prices = [p["product"]["price"] for p in matching_products]
        compatible_products = [
            p for p in prices if abs(p - avg_order_value) < avg_order_value * 0.5
        ]

        compatibility_score = len(compatible_products) / len(prices)

        return {
            "compatibility_score": compatibility_score,
            "compatible_products": len(compatible_products),
            "price_range": {"min": min(prices), "max": max(prices)},
            "customer_avg": avg_order_value,
        }

    def _calculate_price_probability_factor(self, price: float) -> float:
        """Calculate probability factor based on price"""
        # Assume products between $20-$100 have higher probability
        if 20 <= price <= 100:
            return 0.1
        elif price < 20:
            return 0.05  # Might be perceived as low quality
        else:
            return -0.05  # Might be too expensive

    def _calculate_overall_confidence(self, products: List[Dict]) -> str:
        """Calculate overall confidence in recommendations"""
        if not products:
            return "low"

        high_prob_count = len([p for p in products if p["probability"] > 0.7])
        total_count = len(products)

        if high_prob_count / total_count > 0.6:
            return "high"
        elif high_prob_count / total_count > 0.3:
            return "medium"
        else:
            return "low"

    def _generate_recommendation_reason(self, product_data: Dict) -> str:
        """Generate explanation for why product is recommended"""
        probability = product_data["probability"]
        product = product_data["product"]
        factors = product_data["factors"]

        reasons = []

        if factors["base_match"] > 0.5:
            reasons.append(
                f"matches your preference for {product['category']} products"
            )

        if factors["rating_boost"] > 0.05:
            reasons.append(f"highly rated ({product['rating']}/5.0)")

        if factors["price_factor"] > 0:
            reasons.append("good value for money")

        if probability > 0.8:
            return f"Excellent match - {', '.join(reasons)}"
        elif probability > 0.6:
            return f"Good match - {', '.join(reasons)}"
        else:
            return f"Potential interest - {', '.join(reasons)}"

    def _calculate_satisfaction_score(self, product_data: Dict) -> float:
        """Calculate expected customer satisfaction score"""
        probability = product_data["probability"]
        rating = product_data["product"]["rating"]

        # Combine probability with product rating
        satisfaction = (probability * 0.7) + ((rating / 5.0) * 0.3)
        return round(satisfaction, 2)

    def _assess_personalization_level(self, recommendations: List[Dict]) -> str:
        """Assess how personalized the recommendations are"""
        if not recommendations:
            return "none"

        avg_confidence = sum(
            1 for r in recommendations if r["confidence"] == "high"
        ) / len(recommendations)

        if avg_confidence > 0.6:
            return "high"
        elif avg_confidence > 0.3:
            return "medium"
        else:
            return "low"
