"""
Configuration management for the routing agent system with multi-API support
"""

import os
from typing import Dict, Any, Optional
from pydantic import Field
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Settings(BaseSettings):
    """Application settings with environment variable support"""

    # API Provider Selection
    api_provider: str = Field("gemini", env="API_PROVIDER")

    # OpenAI Configuration (kept for backward compatibility)
    openai_api_key: Optional[str] = Field(None, env="OPENAI_API_KEY")
    openai_model: str = Field("gpt-3.5-turbo", env="OPENAI_MODEL")
    openai_temperature: float = Field(0.1, env="OPENAI_TEMPERATURE")

    # Grok API Configuration
    grok_api_key: Optional[str] = Field(None, env="GROK_API_KEY")
    grok_model: str = Field("grok-beta", env="GROK_MODEL")

    # Gemini API Configuration
    gemini_api_key: Optional[str] = Field(None, env="GEMINI_API_KEY")
    gemini_model: str = Field("gemini-1.5-flash", env="GEMINI_MODEL")

    # Generic API Settings
    api_temperature: float = Field(0.1, env="API_TEMPERATURE")

    # Application Settings
    log_level: str = Field("INFO", env="LOG_LEVEL")
    debug: bool = Field(False, env="DEBUG")

    # Agent Configuration
    default_confidence_threshold: float = Field(0.7, env="DEFAULT_CONFIDENCE_THRESHOLD")
    fallback_agent: str = Field("customer_care", env="FALLBACK_AGENT")
    max_retries: int = Field(3, env="MAX_RETRIES")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


class ConfigManager:
    """Manages configuration for the routing agent system with multi-API support"""

    def __init__(self):
        self.settings = Settings()
        self._agent_configs = self._load_agent_configs()

    def _load_agent_configs(self) -> Dict[str, Dict[str, Any]]:
        """Load agent-specific configurations"""
        return {
            "profiling": {
                "name": "Profiling Agent",
                "description": "Handles customer analysis and product recommendations",
                "keywords": [
                    # ✅ PROFILING / SHOPPING / RECOMMENDATIONS
                    "recommend",
                    "suggest",
                    "best",
                    "top",
                    "cheap",
                    "budget",
                    "under",
                    "deal",
                    "gaming",
                    "laptop",
                    "phone",
                    "headphones",
                    "pc",
                    "console",
                    "monitor",
                    "similar to",
                    "compare",
                    "versus",
                    "vs",
                    "alternative",
                    "worth buying",
                    "good graphics",
                    "rtx",
                    "gpu",
                    "specs",
                    "performance",
                    "review",
                ],
                "confidence_threshold": 0.8,
            },
            "ticketing": {
                "name": "Ticketing Agent",
                "description": "Manages tickets and sentiment analysis",
                "keywords": [
                    # ✅ TICKETING / RETURNS / DAMAGE
                    "ticket",
                    "support ticket",
                    "create",
                    "file",
                    "complaint",
                    "claim",
                    "damaged",
                    "broken",
                    "defective",
                    "package",
                    "delivery",
                    "shipping",
                    "return",
                    "refund",
                    "replacement",
                    "missing item",
                    "wrong item",
                    "where is my order",
                    "wismo",
                    "eta",
                    "courier",
                    "carrier",
                ],
                "confidence_threshold": 0.8,
            },
            "troubleshooting": {
                "name": "Troubleshooting Agent",
                "description": "Handles technical issues and error analysis",
                "keywords": [
                    # ✅ TECHNICAL / ERRORS / BUGS
                    "error",
                    "error code",
                    "500",
                    "404",
                    "403",
                    "503",
                    "failed",
                    "failure",
                    "crash",
                    "freeze",
                    "blank page",
                    "timeout",
                    "slow",
                    "not loading",
                    "payment failed",
                    "checkout",
                    "login",
                    "sign in",
                    "password",
                    "otp",
                    "website",
                    "app",
                    "button not working",
                    "link broken",
                    "bug",
                ],
                "confidence_threshold": 0.8,
            },
            "customer_care": {
                "name": "Customer Care Agent",
                "description": "General inquiries and escalations",
                "keywords": [
                    # ✅ UPDATED CUSTOMER CARE / GENERAL HELP
                    "help",
                    "assistance",
                    "support",
                    "contact",
                    "human",
                    "representative",
                    "account",
                    "profile",
                    "my account",
                    "login",
                    "sign in",
                    "password",
                    "reset",
                    "subscription",
                    "billing",
                    "invoice",
                    "charge",
                    "payment method",
                    "cancel",
                    "upgrade",
                    "downgrade",
                    "plan",
                    "price",
                    "not sure",
                    "general question",
                    "information",
                    "hours",
                    "phone number",
                    "email",
                    "live chat",
                    "callback",
                    "feedback",
                    "compliment",
                    "complaint",
                    "how do i",
                    "where can i",
                    "what is",
                    "who can",
                    "when will",
                    "policy",
                    "terms",
                    "privacy",
                    "refund policy",
                    "return window",
                    "department",
                    "which department",
                    "don’t know",
                    "no idea",
                    "unsure",
                ],
                "confidence_threshold": 0.70,
            },
        }

    @property
    def openai_config(self) -> Dict[str, Any]:
        """Get API configuration supporting multiple providers"""
        provider = self.settings.api_provider.lower()

        if provider == "gemini":
            return {
                "api_key": self.settings.gemini_api_key,
                "model": self.settings.gemini_model,
                "temperature": self.settings.api_temperature,
                "provider": "gemini",
            }
        elif provider == "grok":
            return {
                "api_key": self.settings.grok_api_key,
                "model": self.settings.grok_model,
                "temperature": self.settings.api_temperature,
                "base_url": "https://api.x.ai/v1",
                "provider": "grok",
            }
        elif provider == "mock":
            return {
                "api_key": "mock-key-for-testing",
                "model": "mock-model",
                "temperature": self.settings.api_temperature,
                "provider": "mock",
            }
        else:
            return {
                "api_key": self.settings.openai_api_key,
                "model": self.settings.openai_model,
                "temperature": self.settings.openai_temperature,
                "provider": "openai",
            }

    @property
    def routing_config(self) -> Dict[str, Any]:
        return {
            "confidence_threshold": self.settings.default_confidence_threshold,
            "fallback_agent": self.settings.fallback_agent,
            "max_retries": self.settings.max_retries,
        }

    def get_agent_config(self, agent_name: str) -> Dict[str, Any]:
        return self._agent_configs.get(agent_name, {})

    @property
    def agent_configs(self) -> Dict[str, Dict[str, Any]]:
        return self._agent_configs

    def get_current_provider(self) -> str:
        """Get the currently configured API provider"""
        return self.settings.api_provider.lower()

    def validate_api_config(self) -> tuple[bool, str]:
        """Validate the current API configuration"""
        provider = self.settings.api_provider.lower()

        if provider == "gemini":
            if not self.settings.gemini_api_key:
                return False, "GEMINI_API_KEY is required when API_PROVIDER=gemini"
            if not self.settings.gemini_api_key.startswith("AIza"):
                return False, "Gemini API key should start with 'AIza'"
        elif provider == "grok":
            if not self.settings.grok_api_key:
                return False, "GROK_API_KEY is required when API_PROVIDER=grok"
        elif provider == "openai":
            if not self.settings.openai_api_key:
                return False, "OPENAI_API_KEY is required when API_PROVIDER=openai"
        elif provider == "mock":
            pass
        else:
            return False, f"Unknown API provider: {provider}"

        return True, "Configuration is valid"


# Global configuration instance
config_manager = ConfigManager()
