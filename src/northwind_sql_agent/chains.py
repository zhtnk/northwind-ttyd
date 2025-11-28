"""LangChain chain and agent builders for the Northwind backend.

This module defines factory functions for constructing the core LangChain
components used by the API:

* A ChatOpenAI LLM instance.
* A SQL agent capable of interacting with the Northwind database.
* A chain that generates SQL queries from natural-language questions.
* A chain that produces natural-language answers from SQL results.

All chains and the agent are wired with a Langfuse callback handler so that
invocations are traced and observable in Langfuse.
"""

from langchain_classic.chains.sql_database.query import create_sql_query_chain
from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.utilities import SQLDatabase
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from langfuse.langchain import CallbackHandler

from .config import logger


def get_langfuse_handler() -> CallbackHandler:
    """Create a new Langfuse callback handler instance.

    Returns:
        CallbackHandler: A callback handler that sends LangChain traces
        and observations to Langfuse.
    """
    return CallbackHandler()


def build_llm() -> ChatOpenAI:
    """Build and configure the main LLM used by the backend.

    The LLM is initialized with a Langfuse callback handler so that all
    calls are traced. The model and temperature are fixed here to keep
    configuration centralized.

    Returns:
        ChatOpenAI: A configured ChatOpenAI instance.
    """
    handler = get_langfuse_handler()
    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0,
        callbacks=[handler],
    )
    logger.info("LLM created")
    return llm


def build_agent(db: SQLDatabase, llm: ChatOpenAI) -> Runnable:
    """Build a SQL agent for interacting with the Northwind database.

    The agent is constructed using LangChain's SQL agent toolkit and is
    configured to use the provided LLM and SQLDatabase. A Langfuse callback
    handler is attached so that agent runs are traced.

    Args:
        db: The SQLDatabase instance representing the Northwind database.
        llm: The LLM that the agent uses to reason about queries.

    Returns:
        Runnable: A runnable agent that accepts an input dict (with an
        ``"input"`` field) and returns a dict with an ``"output"`` field.
    """
    handler = get_langfuse_handler()
    agent = create_sql_agent(
        llm=llm,
        db=db,
        agent_type="openai-tools",
        verbose=True,
        top_k=10,
        callbacks=[handler],
    )
    logger.info("SQL agent created")
    return agent


def build_sql_query_chain(llm: ChatOpenAI, db: SQLDatabase) -> Runnable:
    """Build a chain that generates SQL from natural-language questions.

    The chain leverages the database schema from ``db`` and the provided
    LLM to synthesize SQL queries. A Langfuse callback handler is attached
    so that each invocation is traced.

    Args:
        llm: The LLM used to generate SQL queries.
        db: The SQLDatabase that provides schema information.

    Returns:
        Runnable: A runnable chain that accepts a dict with a ``"question"``
        field and returns a string containing a SQL query.
    """
    handler = get_langfuse_handler()
    chain = create_sql_query_chain(llm, db)
    chain = chain.with_config(callbacks=[handler])
    logger.info("SQL query chain created")
    return chain


def build_answer_chain(llm: ChatOpenAI) -> Runnable:
    """Build a chain that produces natural-language answers from SQL results.

    This chain takes the original question, the generated SQL query, and
    the textual representation of the SQL result, then asks the LLM to
    compose a concise, human-readable answer. A Langfuse callback handler
    is attached so that invocations are traced.

    Args:
        llm: The LLM used to generate the final natural-language answer.

    Returns:
        Runnable: A runnable chain that accepts a mapping with ``question``,
        ``query``, and ``result`` fields and returns a string answer.
    """
    handler = get_langfuse_handler()

    answer_prompt = PromptTemplate.from_template(
        """You are a data analyst working with the Northwind SQL database.

        Based on the user's question, the corresponding SQL query, and the SQL result,
        answer the user's question in a concise and clear way.

        Question: {question}
        SQLQuery: {query}
        SQLResult:
        {result}

        Answer:"""
    )

    chain = answer_prompt | llm | StrOutputParser()
    chain = chain.with_config(callbacks=[handler])
    logger.info("Answer chain created")
    return chain
