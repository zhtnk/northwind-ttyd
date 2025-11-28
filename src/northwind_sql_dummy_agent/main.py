"""Standalone interactive CLI for the Northwind SQL agent.

This script provides a simple terminal-based interface that allows a user
to ask natural-language questions about the Northwind database. An LLM-
powered SQL agent generates and executes the appropriate SQL queries and
returns human-readable answers.

This file is intentionally lightweight and separate from the main backend
application to allow quick experimentation and manual testing.
"""

import os
from typing import Any

from dotenv import load_dotenv
from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.utilities import SQLDatabase
from langchain_openai import ChatOpenAI

load_dotenv()


def get_db() -> SQLDatabase:
    """Initialize and return a SQLDatabase connected to Northwind.

    Reads the database URI from the environment via ``NORTHWIND_DB_URI`` and
    restricts the connection to a predefined set of Northwind tables.

    Returns:
        SQLDatabase: A configured LangChain SQLDatabase instance.
    """
    uri = os.environ.get("NORTHWIND_DB_URI")

    include_tables = [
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

    db = SQLDatabase.from_uri(uri, include_tables=include_tables)
    print("Dialect:", db.dialect)
    print("Tables:", db.get_usable_table_names())
    return db


def build_agent(db: SQLDatabase) -> Any:
    """Create an interactive SQL agent backed by ChatOpenAI.

    Args:
        db (SQLDatabase): Database object representing the Northwind schema.

    Returns:
        Any: A LangChain runnable SQL agent that accepts ``{"input": ...}``
        and returns ``{"output": ...}``.
    """
    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0,
    )

    agent = create_sql_agent(
        llm=llm,
        db=db,
        agent_type="openai-tools",
        verbose=True,
        top_k=10,
    )

    return agent


def chat(agent: Any) -> None:
    """Run an interactive REPL loop for querying the SQL agent.

    The function prints a prompt, waits for user input, sends the question
    to the agent, and prints the resulting answer. Typing ``exit`` or ``quit``
    terminates the loop.

    Args:
        agent (Any): A runnable SQL agent created via ``build_agent``.
    """
    while True:
        question = input("\n❓ Твоє питання: ").strip()
        if question.lower() in {"exit", "quit", "Все, до побачення"}:
            print("Bye!")
            break

        result = agent.invoke({"input": question})

        print("\n🧠 Відповідь:")
        print(result["output"])


def main() -> None:
    """Entrypoint for the standalone CLI agent.

    Initializes the database, builds the SQL agent, and starts the
    interactive chat loop.

    Returns:
        None
    """
    db = get_db()
    agent = build_agent(db)
    chat(agent)


if __name__ == "__main__":
    main()
