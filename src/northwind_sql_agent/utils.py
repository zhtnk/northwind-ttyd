"""Utility functions for cleaning and extracting SQL from LLM outputs.

This module provides helpers for:
* Removing Markdown formatting from SQL blocks (e.g., ```sql ... ```).
* Extracting SQL queries from LLM-generated text that may contain
  prefixes such as "SQLQuery:" or fenced code blocks.
"""

import re


def strip_sql_markdown(sql: str) -> str:
    """Remove Markdown fencing and normalize SQL text.

    This function strips common Markdown wrappers around SQL queries,
    such as `````sql ...````, trims whitespace, and ensures that the
    final SQL string ends with a semicolon.

    Args:
        sql (str): The raw SQL string, potentially containing Markdown
            formatting or missing a terminating semicolon.

    Returns:
        str: A cleaned SQL statement suitable for execution.
    """
    s = sql.strip()
    s = re.sub(r"^```sql\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^```\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    s = s.strip()
    if not s.endswith(";"):
        s = s + ";"
    return s


def extract_sql_from_llm_output(text: str) -> str:
    """Extract a SQL query from an LLM-generated output string.

    The model may return SQL in different formats, including embedded
    within text, following a prefix like ``SQLQuery:``, or wrapped in
    fenced Markdown blocks. This function normalizes the output and
    cleans it via ``strip_sql_markdown``.

    Args:
        text (str): Raw output from an LLM, potentially containing SQL
            code blocks or additional explanation text.

    Returns:
        str: A cleaned SQL statement extracted from the input.
    """
    s = text.strip()

    if "SQLQuery:" in s:
        s = s.split("SQLQuery:", 1)[1].strip()

    return strip_sql_markdown(s)
