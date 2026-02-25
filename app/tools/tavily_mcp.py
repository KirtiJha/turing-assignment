"""Tavily MCP client – connects to the remote Tavily MCP server for web search.

Uses the ``mcp`` Python SDK with *Streamable HTTP* transport (falls back to
SSE) to call the ``tavily_search`` / ``search`` tool exposed by the remote
Tavily MCP server.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from app.config import TAVILY_API_KEY, TAVILY_MCP_URL

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Low‑level helpers
# ═══════════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def _get_session() -> AsyncIterator[ClientSession]:
    """Open a short‑lived MCP session to the remote Tavily server."""
    headers = {"Authorization": f"Bearer {TAVILY_API_KEY}"}
    async with streamablehttp_client(
        url=TAVILY_MCP_URL,
        headers=headers,
    ) as (read_stream, write_stream, _):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            yield session


async def _discover_search_tool(session: ClientSession) -> str:
    """Return the name of the first search‑related tool exposed by the server."""
    tools_result = await session.list_tools()
    for tool in tools_result.tools:
        if "search" in tool.name.lower():
            return tool.name
    # Fallback names to try
    for fallback in ("tavily_search", "search", "web_search"):
        return fallback
    raise RuntimeError("No search tool found on the Tavily MCP server")


# ═══════════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════════

async def tavily_search(query: str, max_results: int = 5) -> str:
    """Run a web search via the remote Tavily MCP server.

    Parameters
    ----------
    query:
        The search query string.
    max_results:
        Maximum number of results to request.

    Returns
    -------
    str
        Concatenated textual results from Tavily, or an error message
        prefixed with ``[SEARCH_ERROR]`` if the call fails.
    """
    try:
        async with _get_session() as session:
            tool_name = await _discover_search_tool(session)
            result = await session.call_tool(
                tool_name,
                arguments={"query": query, "max_results": max_results},
            )
            # MCP call_tool returns result.content – list of content blocks
            texts: list[str] = []
            for block in result.content:
                if hasattr(block, "text"):
                    texts.append(block.text)
            return "\n\n".join(texts) if texts else "[SEARCH_ERROR] Empty response from Tavily"
    except Exception as exc:  # noqa: BLE001
        logger.exception("Tavily MCP search failed")
        return f"[SEARCH_ERROR] {exc}"
