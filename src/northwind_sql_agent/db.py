"""Database utilities for the Northwind Talk-To-Your-Data backend.

This module provides helper functions for establishing a connection to the
Northwind database and executing raw SQL queries. It uses LangChain's
``SQLDatabase`` wrapper as well as SQLAlchemy's execution engine.

Functions:
    get_db: Initialize and return a configured SQLDatabase instance.
    run_sql_with_metadata: Execute a SQL query and return column names
        along with result rows.
"""

from typing import Any, List, Tuple

from langchain_community.utilities import SQLDatabase
from sqlalchemy import text as sql_text

from .config import get_db_uri, logger

INCLUDE_TABLES = [
    "orders",
    "order_details",
    "customers",
    "employees",
    "products",
    "categories",
    "suppliers",
    "shippers",
    "employee_territories",
    "territories",
    "region",
    "us_states",
]


def get_db() -> SQLDatabase:
    """Create and configure a SQLDatabase connection to Northwind.

    The function loads the database URI from configuration, initializes a
    LangChain ``SQLDatabase`` instance with a selected subset of tables,
    and enables SQL echoing for debugging purposes.

    Returns:
        SQLDatabase: A configured database wrapper with an underlying
        SQLAlchemy engine.
    """
    uri = get_db_uri()

    db = SQLDatabase.from_uri(
        uri,
        include_tables=INCLUDE_TABLES,
        engine_args={"echo": True},
    )

    logger.info("Connected to DB. Tables: %s", db.get_usable_table_names())
    return db


def run_sql_with_metadata(
    db: SQLDatabase,
    sql: str,
) -> Tuple[List[str], List[List[Any]]]:
    """Execute a SQL query and return both column names and row data.

    This function uses the underlying SQLAlchemy engine of the provided
    ``SQLDatabase`` instance to execute raw SQL. It returns structured
    metadata suitable for consumption by API or UI layers, such as table
    headers and row values.

    Args:
        db (SQLDatabase): An initialized database connection wrapper.
        sql (str): A SQL query string to execute.

    Returns:
        Tuple[List[str], List[List[Any]]]:
            A tuple where:
            * The first element is a list of column names.
            * The second element is a list of rows, each represented
              as a list of values.
    """
    logger.info("Executing SQL: %s", sql)
    rows: List[List[Any]] = []
    columns: List[str] = []

    with db._engine.connect() as conn:
        result = conn.execute(sql_text(sql))
        columns = list(result.keys())
        for row in result:
            rows.append(list(row))

    logger.info("Got %d rows", len(rows))
    return columns, rows
