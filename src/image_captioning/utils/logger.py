"""Centralised logging setup for image-captioning.
It creates a reusable logger so every part of your project prints logs in the same format."""

from __future__ import annotations #It tells Python: “Don’t evaluate type hints immediately — treat them as text (strings) for now.”

import logging
import os
import sys

def get_logger(name: str) -> logging.Logger:

    # Reads environment variable LOG_LEVEL, If not set → uses "INFO"
    # It controls how much logging detail you see.
    # DEBUG	: very detailed logs use in development, INFO: general flow used in	normal use.
    level_name = os.getenv("LOG_LEVEL","INFO").upper()
    # Convert string to logging level, Convert: "DEBUG" → logging.DEBUG, "INFO" → logging.INFO, If invalid → default INFO
    level = getattr(logging, level_name, logging.INFO)

    # Create logger object
    logger = logging.getLogger(name)

    # Avoid duplicate handlers
    if logger.handlers:
        return logger
    
    logger.setLevel(level)
    
    # Send logs to terminal (console).
    handler = logging.StreamHandler(sys.stdout)
    # Set log level
    handler.setLevel(level)

    # Format logs, Ex: 2026-05-28 16:30:10 | INFO     | model | Loading BLIP model
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    handler.setFormatter(formatter)
    # Attach handler to logger
    logger.addHandler(handler)

    # Stop duplicate logs
    logger.propagate = False
    
    return logger