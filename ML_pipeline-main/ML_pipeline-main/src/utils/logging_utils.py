"""
Logging utilities for the Student Risk Prediction System.
Provides centralized logging configuration following university standards.
"""

import logging
import logging.handlers
from pathlib import Path

from ..config import app_config


def setup_logging():
    """Setup comprehensive logging configuration."""
    # Create logger
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, app_config.logging.log_level.upper()))

    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # Create formatters
    file_formatter = logging.Formatter(app_config.logging.log_format)
    console_formatter = logging.Formatter(
        '%(levelname)s - %(message)s'
    )

    # File handler with rotation
    log_file = Path(app_config.logging.log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.handlers.RotatingFileHandler(
        app_config.logging.log_file,
        maxBytes=10*1024*1024,  # 10MB
        backupCount=5
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(file_formatter)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(console_formatter)

    # Add handlers to logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # Log startup message
    logger.info("="*60)
    logger.info("Student Risk Prediction System Started")
    logger.info("="*60)
    logger.info(f"Log level: {app_config.logging.log_level}")
    logger.info(f"Log file: {app_config.logging.log_file}")


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance with the specified name."""
    return logging.getLogger(name)


