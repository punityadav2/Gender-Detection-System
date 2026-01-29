"""
Structured logging configuration.
Sets up both file and console logging with proper formatters.
"""

import logging
import logging.handlers
from pathlib import Path
from datetime import datetime
from ..config.settings import settings


def setup_logging() -> logging.Logger:
    """
    Configure structured logging for the application.
    
    Returns:
        logging.Logger: Configured root logger instance
    
    Example:
        >>> logger = setup_logging()
        >>> logger.info("Application started")
    """
    
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, settings.log_level.upper()))
    
    # Prevent duplicate logs
    if root_logger.hasHandlers():
        root_logger.handlers.clear()
    
    # Log format with timestamp, logger name, level, and message
    formatter = logging.Formatter(
        settings.log_format,
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Console handler
    if settings.log_to_console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(getattr(logging, settings.log_level.upper()))
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)
    
    # File handler with rotation
    if settings.log_to_file:
        log_file = settings.log_path / f"app_{datetime.now().strftime('%Y%m%d')}.log"
        
        # Rotating file handler - 5 files max, 5MB each
        file_handler = logging.handlers.RotatingFileHandler(
            filename=log_file,
            maxBytes=5_000_000,  # 5MB
            backupCount=5,
            encoding="utf-8"
        )
        file_handler.setLevel(getattr(logging, settings.log_level.upper()))
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for a specific module.
    
    Args:
        name: Module name (typically __name__)
    
    Returns:
        logging.Logger: Configured logger for the module
    
    Example:
        >>> logger = get_logger(__name__)
        >>> logger.debug("Debug message")
    """
    return logging.getLogger(name)
