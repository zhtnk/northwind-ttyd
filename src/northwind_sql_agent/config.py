"""Configuration utilities for the Northwind Talk-To-Your-Data backend.

This module initializes logging, loads environment variables, and provides
helpers for accessing configuration values such as the database URI.
"""

import logging
import os

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)

logger = logging.getLogger("northwind_sql_agent")


def get_db_uri() -> str:
    """Return the database connection URI from the environment.

    Returns:
        str: The value of the ``NORTHWIND_DB_URI`` environment variable.
        If the variable is not set, returns ``None``.
    """
    return os.environ.get("NORTHWIND_DB_URI")
