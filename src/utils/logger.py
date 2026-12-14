
"""
Centralized logging configuration for the Enterprise RAG Assistant.
"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.utils.config_loader import load_config


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

APP_CONFIG = load_config()
LOGGING_CONFIG = APP_CONFIG.get("logging", {})

if not isinstance(LOGGING_CONFIG, dict):
    raise ValueError(
        "Invalid logging configuration in config.yaml."
    )

LOG_LEVEL_NAME = LOGGING_CONFIG.get("level", "INFO")

if not isinstance(LOG_LEVEL_NAME, str):
    raise ValueError(
        "logging.level must be a string."
    )

LOG_LEVEL = getattr(
    logging,
    LOG_LEVEL_NAME.strip().upper(),
    None,
)

if not isinstance(LOG_LEVEL, int):
    raise ValueError(
        f"Invalid logging level: {LOG_LEVEL_NAME}"
    )

LOG_DIRECTORY = LOGGING_CONFIG.get(
    "directory",
    "logs",
)

LOG_FILENAME = LOGGING_CONFIG.get(
    "filename",
    "application.log",
)

if not isinstance(LOG_DIRECTORY, str) or not LOG_DIRECTORY.strip():
    raise ValueError(
        "logging.directory must be a non-empty string."
    )

if not isinstance(LOG_FILENAME, str) or not LOG_FILENAME.strip():
    raise ValueError(
        "logging.filename must be a non-empty string."
    )

LOG_DIR = PROJECT_ROOT / LOG_DIRECTORY
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / LOG_FILENAME


# ==================================================
# LOGGER FACTORY
# ==================================================

def get_logger(name: str) -> logging.Logger:
    """
    Return a reusable application logger.

    Logs are written to both the console and a rotating log file.
    """

    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            "Logger name must be a non-empty string."
        )

    logger = logging.getLogger(name.strip())

    # Avoid adding duplicate handlers.
    if logger.handlers:
        return logger

    logger.setLevel(LOG_LEVEL)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt=(
            "%(asctime)s | %(levelname)-8s | "
            "%(name)s | %(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler.
    console_handler = logging.StreamHandler()
    console_handler.setLevel(LOG_LEVEL)
    console_handler.setFormatter(formatter)

    # Rotating file handler.
    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(LOG_LEVEL)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger
