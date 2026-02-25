"""LangGraph workflow definition with Command‑based routing.

Build and compile the multi‑agent graph using:
- ``Command`` returns for all edge routing
- ``interrupt()`` for human‑in‑the‑loop in the Clarity Agent
- ``MongoDBSaver`` for persistent cross‑session checkpointing
"""

from __future__ import annotations

import logging
from typing import Optional

from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import START, StateGraph
from pymongo import MongoClient

from app.agents.clarity import clarity_node
from app.agents.research import research_node
from app.agents.synthesis import synthesis_node
from app.agents.validator import validator_node
from app.config import MONGODB_DB_NAME, MONGODB_URI
from app.models.state import AgentState

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# MongoDB connection pool (single client reused across the process lifetime)
# ═══════════════════════════════════════════════════════════════════════════════
_mongo_client: Optional[MongoClient] = None
_checkpointer: Optional[MongoDBSaver] = None


def _get_checkpointer() -> MongoDBSaver:
    """Return a singleton ``MongoDBSaver`` backed by a pooled MongoClient."""
    global _mongo_client, _checkpointer
    if _checkpointer is None:
        _mongo_client = MongoClient(
            MONGODB_URI,
            maxPoolSize=20,
            minPoolSize=2,
            maxIdleTimeMS=30_000,
            connectTimeoutMS=5_000,
            serverSelectionTimeoutMS=5_000,
        )
        _checkpointer = MongoDBSaver(
            client=_mongo_client,
            db_name=MONGODB_DB_NAME,
            serde=JsonPlusSerializer(),
        )
        logger.info("MongoDB checkpointer initialised (pooled connection)")
    return _checkpointer


def close_checkpointer() -> None:
    """Close the MongoDB client – call on app shutdown."""
    global _mongo_client, _checkpointer
    if _mongo_client is not None:
        _mongo_client.close()
        logger.info("MongoDB client closed")
    _mongo_client = None
    _checkpointer = None


def list_threads(user_id: str) -> list[dict]:
    """Return all threads belonging to *user_id*.

    Queries the ``checkpoints`` collection for distinct ``thread_id`` values
    that start with the given *user_id* prefix, along with the latest
    checkpoint timestamp for each thread.

    Returns a list of ``{"thread_id": ..., "last_active": ...}`` dicts
    sorted by most-recently-active first.
    """
    _get_checkpointer()  # ensure client is initialised
    assert _mongo_client is not None
    db = _mongo_client[MONGODB_DB_NAME]
    collection = db["checkpoints"]

    pipeline = [
        {"$match": {"thread_id": {"$regex": f"^{user_id}"}}},
        {
            "$group": {
                "_id": "$thread_id",
                "last_active": {"$max": "$checkpoint_id"},
            }
        },
        {"$sort": {"last_active": -1}},
    ]
    results = list(collection.aggregate(pipeline))
    return [
        {"thread_id": r["_id"], "last_active": r["last_active"]}
        for r in results
    ]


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


def get_graph():
    """Return the compiled graph backed by MongoDB persistence.

    Uses a **pooled** ``MongoClient`` under the hood so simultaneous
    requests share connections instead of creating one per call.
    """
    checkpointer = _get_checkpointer()
    builder = _build_graph()
    graph = builder.compile(checkpointer=checkpointer)
    logger.info("Graph compiled with MongoDB checkpointer")
    return graph


def get_graph_without_persistence():
    """Return the compiled graph **without** persistence (for quick tests)."""
    from langgraph.checkpoint.memory import MemorySaver

    builder = _build_graph()
    return builder.compile(checkpointer=MemorySaver())
