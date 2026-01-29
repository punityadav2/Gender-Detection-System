"""
Central logger instance for the application.
Provides a pre-configured logger accessible throughout the codebase.
"""

from .logging_config import setup_logging, get_logger

# Initialize logging on import
setup_logging()

# Create root logger
logger = get_logger(__name__)
