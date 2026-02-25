"""Research Agent – searches for company information using the Tavily MCP tool.

Returns a ``Command`` routing to **validator_agent** (confidence < 6) or
**synthesis_agent** (confidence ≥ 6).
"""

from __future__ import annotations

import logging
from typing import Literal

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from app.llm import get_structured_llm, trim_history
from app.models.state import AgentState, ResearchOutput
from app.tools.tavily_mcp import tavily_search

logger = logging.getLogger(__name__)

# ── LLM with structured output ───────────────────────────────────────────────
_structured_llm = get_structured_llm(ResearchOutput)

SYSTEM_PROMPT = """\
You are the Research Agent. Given the user query and any web search results,
compile detailed, factual research findings about the company or topic.

Guidelines:
1. Synthesise the raw search results into coherent findings.
2. Assign a confidence_score from 0 to 10 reflecting how completely the
   findings answer the user's query:
   - 8‑10: comprehensive, well‑sourced answer
   - 5‑7: partial but useful
   - 0‑4: minimal / irrelevant data
3. List the sources you used.
4. If previous research exists (from a re‑search loop), integrate and improve
   upon it—do NOT discard prior findings.

Respond with valid JSON matching this schema:
{{
  "findings": "<detailed research findings>",
  "confidence_score": <0‑10>,
  "sources": ["<url or reference>", ...]
}}
"""


async def research_node(
    state: AgentState,
    config: RunnableConfig,
) -> Command[Literal["validator_agent", "synthesis_agent"]]:
    """Search for information and produce research findings."""

    query = state.user_query or (
        state.messages[-1].content if state.messages else "company research"
    )

    # ── Run Tavily MCP search ────────────────────────────────────────────
    search_results = await tavily_search(query)
    logger.info("Tavily search completed (%d chars)", len(search_results))

    # ── Build LLM prompt ─────────────────────────────────────────────────
    prompt_messages = [SystemMessage(content=SYSTEM_PROMPT)]
    # Include trimmed conversation history for multi‑turn context
    for msg in trim_history(state.messages):
        prompt_messages.append(msg)

    # Add search results as a system message
    context_parts = [f"## Web Search Results\n{search_results}"]
    if state.research_findings:
        context_parts.append(
            f"## Previous Research Findings\n{state.research_findings}"
        )
    prompt_messages.append(
        SystemMessage(content="\n\n".join(context_parts))
    )

    # ── Structured LLM call (config propagates callbacks / tracing) ────
    result: ResearchOutput = await _structured_llm.ainvoke(prompt_messages, config=config)
    logger.info(
        "Research confidence=%.1f  sources=%d",
        result.confidence_score,
        len(result.sources),
    )

    sources_text = "\n".join(f"- {s}" for s in result.sources) if result.sources else ""
    findings_with_sources = result.findings
    if sources_text:
        findings_with_sources += f"\n\n**Sources:**\n{sources_text}"

    update = {
        "research_findings": findings_with_sources,
        "confidence_score": result.confidence_score,
        "messages": [
            AIMessage(
                content=(
                    f"📊 Research completed (confidence: {result.confidence_score}/10). "
                    f"Found {len(result.sources)} sources."
                )
            )
        ],
    }

    # ── Routing via Command ──────────────────────────────────────────────
    if result.confidence_score >= 6:
        return Command(goto="synthesis_agent", update=update)
    else:
        return Command(goto="validator_agent", update=update)
