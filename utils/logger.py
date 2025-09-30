"""
Logging configuration for the routing agent system
"""

import logging
import sys
from typing import Optional
from config.settings import config_manager


def setup_logger(
    name: Optional[str] = None, level: Optional[str] = None
) -> logging.Logger:
    """
    Set up logger with consistent formatting

    Args:
        name: Logger name (defaults to root logger)
        level: Log level (defaults to config setting)

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name or __name__)

    if not logger.handlers:  # Avoid duplicate handlers
        # Set log level
        log_level = level or config_manager.settings.log_level
        logger.setLevel(getattr(logging, log_level.upper()))

        # Create console handler
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(getattr(logging, log_level.upper()))

        # Create formatter
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)

        # Add handler to logger
        logger.addHandler(handler)

        # Prevent propagation to avoid duplicate logs
        logger.propagate = False

    return logger


def get_logger(name: str) -> logging.Logger:
    """Get or create a logger with the given name"""
    return setup_logger(name)


# Create default logger for the package
default_logger = setup_logger("routing_agent")
