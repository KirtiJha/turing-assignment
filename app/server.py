"""FastAPI server with SSE streaming for the multi‑agent system.

Key design decisions:
- ``/chat`` endpoint streams events via Server‑Sent Events (SSE)
- Thread ID = user ID so each user has their own persistent conversation
- ``/chat/resume`` allows resuming after a human‑in‑the‑loop interrupt
- CORS enabled for browser clients
"""

from __future__ import annotations

import json
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.graph.workflow import get_graph

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# Application lifespan – warm up graph once
# ═══════════════════════════════════════════════════════════════════════════════
_graph = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _graph
    _graph = await get_graph()
    logger.info("Graph ready")
    yield


app = FastAPI(
    title="Multi‑Agent Company Research System",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═══════════════════════════════════════════════════════════════════════════════
# Request / response schemas
# ═══════════════════════════════════════════════════════════════════════════════


class ChatRequest(BaseModel):
    """Incoming chat message from a user."""

    user_id: str = Field(description="Unique identifier for the logged‑in user")
    message: str = Field(description="User's query text")
    thread_id: Optional[str] = Field(
        default=None,
        description="Optional thread ID; defaults to user_id for persistence",
    )


class ResumeRequest(BaseModel):
    """Resume after a human‑in‑the‑loop interrupt."""

    user_id: str = Field(description="Unique identifier for the logged‑in user")
    clarification: str = Field(description="User's clarification response")
    thread_id: Optional[str] = Field(default=None)


class HealthResponse(BaseModel):
    status: str = "ok"


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _thread_config(user_id: str, thread_id: Optional[str] = None) -> dict:
    """Build LangGraph ``config`` with a deterministic thread id per user."""
    tid = thread_id or user_id
    return {"configurable": {"thread_id": tid}}


def _serialize_event(event: dict[str, Any]) -> str:
    """Best‑effort JSON serialisation of a stream event."""
    try:
        return json.dumps(event, default=str)
    except TypeError:
        return json.dumps({"raw": str(event)})


async def _stream_graph(
    input_data: dict[str, Any],
    config: dict,
    *,
    resume_value: Any = None,
) -> AsyncIterator[dict[str, str]]:
    """Yield SSE‑formatted dicts from ``astream_events``."""
    assert _graph is not None, "Graph not initialised"

    try:
        if resume_value is not None:
            # Resume from interrupt – use Command
            from langgraph.types import Command

            stream = _graph.astream(
                Command(resume=resume_value),
                config=config,
                stream_mode="updates",
            )
        else:
            stream = _graph.astream(
                input_data,
                config=config,
                stream_mode="updates",
            )

        async for chunk in stream:
            yield {"event": "update", "data": _serialize_event(chunk)}

        # Fetch snapshot to check for interrupt
        snapshot = await _graph.aget_state(config)
        if snapshot.next:
            # Graph is paused (interrupt)
            interrupt_data = None
            if snapshot.tasks:
                for task in snapshot.tasks:
                    if hasattr(task, "interrupts") and task.interrupts:
                        interrupt_data = task.interrupts[0].value
                        break
            yield {
                "event": "interrupt",
                "data": json.dumps(
                    {
                        "type": "clarification_needed",
                        "paused_at": list(snapshot.next),
                        "interrupt_data": interrupt_data,
                    },
                    default=str,
                ),
            }
        else:
            # Completed – send final state
            final_state = snapshot.values
            final_response = ""
            if isinstance(final_state, dict):
                final_response = final_state.get("final_response", "")
            yield {
                "event": "done",
                "data": json.dumps({"final_response": final_response}, default=str),
            }
    except Exception as exc:
        logger.exception("Stream error")
        yield {"event": "error", "data": json.dumps({"error": str(exc)})}


# ═══════════════════════════════════════════════════════════════════════════════
# Endpoints
# ═══════════════════════════════════════════════════════════════════════════════


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse()


@app.post("/chat")
async def chat(request: ChatRequest):
    """Start or continue a conversation – streamed via SSE."""
    config = _thread_config(request.user_id, request.thread_id)
    input_data = {
        "messages": [HumanMessage(content=request.message)],
        "user_query": request.message,
    }
    return EventSourceResponse(
        _stream_graph(input_data, config),
        media_type="text/event-stream",
    )


@app.post("/chat/resume")
async def resume_chat(request: ResumeRequest):
    """Resume graph execution after a human‑in‑the‑loop interrupt."""
    config = _thread_config(request.user_id, request.thread_id)

    # Verify the graph is actually paused
    snapshot = await _graph.aget_state(config)
    if not snapshot.next:
        raise HTTPException(
            status_code=400,
            detail="No pending interrupt for this thread",
        )

    return EventSourceResponse(
        _stream_graph({}, config, resume_value=request.clarification),
        media_type="text/event-stream",
    )


@app.get("/history/{user_id}")
async def get_history(user_id: str, thread_id: Optional[str] = None):
    """Retrieve conversation history for a user / thread."""
    config = _thread_config(user_id, thread_id)
    snapshot = await _graph.aget_state(config)
    if not snapshot.values:
        return {"messages": []}

    messages = []
    for msg in snapshot.values.get("messages", []):
        messages.append(
            {
                "role": getattr(msg, "type", "unknown"),
                "content": msg.content,
            }
        )
    return {"messages": messages}


@app.post("/thread/new")
async def new_thread(user_id: str):
    """Create a new conversation thread for a user."""
    thread_id = f"{user_id}_{uuid.uuid4().hex[:8]}"
    return {"thread_id": thread_id, "user_id": user_id}
