"""Langfuse client initialization for the Northwind backend.

This module initializes and exposes a shared Langfuse client instance,
which is used throughout the application to trace LLM calls, chains,
and agent executions.
"""

from langfuse import get_client

from .config import logger

langfuse = get_client()
logger.info("Langfuse client initialized: %s", langfuse)
