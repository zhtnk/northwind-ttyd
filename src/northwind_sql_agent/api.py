"""FastAPI application for the Northwind Talk-To-Your-Data backend.

This module exposes HTTP endpoints for interacting with a LangChain-based
SQL agent connected to the Northwind database. It provides:

* A health check endpoint.
* A simple answer endpoint powered by an LLM agent.
* A structured endpoint that returns SQL, columns, rows, and an LLM-generated answer.

All LLM and chain executions are traced via Langfuse using the ``@observe`` decorator.
"""

from typing import Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langfuse import observe

from .chains import build_agent, build_answer_chain, build_llm, build_sql_query_chain
from .config import logger
from .db import get_db, run_sql_with_metadata
from .models import (
    AskRequest,
    AskResponse,
    StructuredAskRequest,
    StructuredAskResponse,
)
from .utils import extract_sql_from_llm_output

db = get_db()
llm = build_llm()
agent = build_agent(db, llm)
sql_query_chain = build_sql_query_chain(llm, db)
answer_chain = build_answer_chain(llm)

app = FastAPI(title="Northwind Talk-To-Your-Data API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> Dict[str, str]:
    """Return a simple health status for the service.

    Returns:
        Dict[str, str]: A dictionary containing the field ``"status"`` with value ``"ok"``.
    """
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
@observe(name="ask_simple")
async def ask(req: AskRequest) -> AskResponse:
    """Handle a simple natural-language question and return an LLM-generated answer.

    Args:
        req (AskRequest): The incoming request containing the user's question.

    Returns:
        AskResponse: A response object containing the text answer.
    """
    logger.info("Received /ask question: %s", req.question)
    result = await agent.ainvoke({"input": req.question})
    answer = result["output"]
    logger.info("Answer length: %d chars", len(answer))
    return AskResponse(answer=answer)


@app.post("/ask/structured", response_model=StructuredAskResponse)
@observe(name="ask_structured")
async def ask_structured(req: StructuredAskRequest) -> StructuredAskResponse:
    """Generate SQL from a question, execute it, and return structured output.

    This endpoint:
    1. Uses an LLM chain to generate a SQL query.
    2. Executes the SQL query against the Northwind database.
    3. Produces a natural-language answer summarizing the results.
    4. Returns all components in a structured format.

    Args:
        req (StructuredAskRequest): The incoming request with the user's question.

    Returns:
        StructuredAskResponse: An object containing:
            * ``answer`` – Natural-language answer.
            * ``sql`` – Generated SQL query.
            * ``columns`` – Result column names.
            * ``rows`` – Result rows as lists.
    """
    question = req.question
    logger.info("Received /ask/structured question: %s", question)

    raw_sql = await sql_query_chain.ainvoke({"question": question})
    clean_sql = extract_sql_from_llm_output(raw_sql)
    logger.info("Generated SQL: %s", clean_sql)

    columns, rows = run_sql_with_metadata(db, clean_sql)

    result_text_lines = [
        "Columns: " + ", ".join(columns),
        "Rows (up to 10 shown):",
    ]
    for r in rows[:10]:
        result_text_lines.append(str(r))
    result_text = "\n".join(result_text_lines)

    answer = await answer_chain.ainvoke(
        {
            "question": question,
            "query": clean_sql,
            "result": result_text,
        }
    )

    return StructuredAskResponse(
        answer=answer,
        sql=clean_sql,
        columns=columns,
        rows=rows,
    )


def run() -> None:
    """Start the FastAPI application using Uvicorn.

    The function is used as the entry point for ``uv run northwind-api``.

    Returns:
        None
    """
    import uvicorn

    uvicorn.run(
        "northwind_sql_agent.api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
