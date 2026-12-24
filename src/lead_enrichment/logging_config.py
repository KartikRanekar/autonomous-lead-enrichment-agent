"""Standard Python logging setup with console and file handlers."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

LOGGER_NAME = "lead_enrichment"
DEFAULT_LOG_FILE = Path("logs/app.log")
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    log_level: str = "INFO",
    log_file: Path = DEFAULT_LOG_FILE,
) -> logging.Logger:
    """Configure console and file logging without duplicating handlers."""
    level = getattr(logging, log_level.strip().upper(), logging.INFO)
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

    resolved_log_file = Path(log_file).resolve()
    resolved_log_file.parent.mkdir(parents=True, exist_ok=True)

    has_console = any(
        isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler)
        for handler in logger.handlers
    )
    if not has_console:
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    has_file = any(
        isinstance(handler, logging.FileHandler)
        and Path(handler.baseFilename).resolve() == resolved_log_file
        for handler in logger.handlers
    )
    if not has_file:
        file_handler = logging.FileHandler(resolved_log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    for handler in logger.handlers:
        handler.setLevel(level)

    return logger
