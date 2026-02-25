"""LangGraph workflow definition with Command‑based routing.

Build and compile the multi‑agent graph using:
- ``Command`` returns for all edge routing
- ``interrupt()`` for human‑in‑the‑loop in the Clarity Agent
- ``AsyncMongoDBSaver`` for persistent cross‑session checkpointing
"""

from __future__ import annotations

import logging

from langgraph.checkpoint.mongodb.aio import AsyncMongoDBSaver
from langgraph.graph import START, StateGraph

from app.agents.clarity import clarity_node
from app.agents.research import research_node
from app.agents.synthesis import synthesis_node
from app.agents.validator import validator_node
from app.config import MONGODB_DB_NAME, MONGODB_URI
from app.models.state import AgentState

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# Graph builder (compiled lazily so checkpointer can be swapped in tests)
# ═══════════════════════════════════════════════════════════════════════════════


def _build_graph() -> StateGraph:
    """Construct the StateGraph (un‑compiled) with all four agent nodes.

    Routing between nodes is entirely handled by the ``Command`` objects
    returned from each node function.  The only explicit edge is
    ``START → clarity_agent`` which kicks off the pipeline.
    """
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("clarity_agent", clarity_node)
    builder.add_node("research_agent", research_node)
    builder.add_node("validator_agent", validator_node)
    builder.add_node("synthesis_agent", synthesis_node)

    # Entry edge – the only explicit edge we need
    builder.add_edge(START, "clarity_agent")

    return builder


async def get_graph():
    """Return the compiled graph backed by MongoDB persistence.

    The ``AsyncMongoDBSaver`` keeps conversation / checkpoint state in
    MongoDB so every user thread can be resumed across server restarts.
    """
    checkpointer = AsyncMongoDBSaver.from_conn_string(
        conn_string=MONGODB_URI,
        db_name=MONGODB_DB_NAME,
    )
    builder = _build_graph()
    graph = builder.compile(checkpointer=checkpointer)
    logger.info("Graph compiled with MongoDB checkpointer")
    return graph


def get_graph_without_persistence():
    """Return the compiled graph **without** persistence (for quick tests)."""
    from langgraph.checkpoint.memory import MemorySaver

    builder = _build_graph()
    return builder.compile(checkpointer=MemorySaver())
