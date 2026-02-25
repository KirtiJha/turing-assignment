"""Validator Agent – reviews research quality and completeness.

Routes back to **research_agent** (if insufficient AND attempts < 3) or
forward to **synthesis_agent**.
"""

from __future__ import annotations

import logging
from typing import Literal

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from app.llm import get_structured_llm
from app.models.state import AgentState, ValidationOutput

logger = logging.getLogger(__name__)

MAX_VALIDATION_ATTEMPTS = 3

# ── LLM with structured output ───────────────────────────────────────────────
_structured_llm = get_structured_llm(ValidationOutput)

SYSTEM_PROMPT = """\
You are the Validator Agent. Your task is to review the research findings and
decide whether they are sufficient to answer the user's original query.

Assessment criteria:
1. Relevance – do the findings actually address the query?
2. Completeness – are key aspects covered?
3. Recency – is the information reasonably up‑to‑date?
4. Factuality – are claims supported by sources?

If insufficient, provide specific suggestions on what additional information
the Research Agent should look for.

Respond with valid JSON matching this schema:
{{
  "validation_result": "sufficient" | "insufficient",
  "reason": "<explanation>",
  "suggestions": "<what to research next, or null>"
}}
"""


async def validator_node(
    state: AgentState,
    config: RunnableConfig,
) -> Command[Literal["research_agent", "synthesis_agent"]]:
    """Validate research quality and decide whether to loop or proceed."""

    attempts = state.validation_attempts + 1

    # ── Build prompt ─────────────────────────────────────────────────────
    prompt_messages = [SystemMessage(content=SYSTEM_PROMPT)]

    prompt_messages.append(
        SystemMessage(
            content=(
                f"## User Query\n{state.user_query}\n\n"
                f"## Research Findings\n{state.research_findings}\n\n"
                f"## Confidence Score\n{state.confidence_score}/10\n\n"
                f"## Validation Attempt\n{attempts} of {MAX_VALIDATION_ATTEMPTS}"
            )
        )
    )

    # ── Structured LLM call (config propagates callbacks / tracing) ────
    result: ValidationOutput = await _structured_llm.ainvoke(prompt_messages, config=config)
    logger.info(
        "Validation attempt=%d  result=%s",
        attempts,
        result.validation_result,
    )

    base_update: dict = {
        "validation_result": result.validation_result,
        "validation_attempts": attempts,
    }

    if result.validation_result == "insufficient" and attempts < MAX_VALIDATION_ATTEMPTS:
        suggestion_text = result.suggestions or "broaden the search terms"
        return Command(
            goto="research_agent",
            update={
                **base_update,
                "user_query": f"{state.user_query} ({suggestion_text})",
                "messages": [
                    AIMessage(
                        content=(
                            f"⚠️ Validation attempt {attempts}: research insufficient – "
                            f"{result.reason}. Retrying research…"
                        )
                    ),
                ],
            },
        )

    # Sufficient OR max attempts reached → move to synthesis
    status_msg = (
        "✅ Research validated as sufficient."
        if result.validation_result == "sufficient"
        else f"⚠️ Max validation attempts ({MAX_VALIDATION_ATTEMPTS}) reached. Proceeding with available data."
    )

    return Command(
        goto="synthesis_agent",
        update={
            **base_update,
            "messages": [AIMessage(content=status_msg)],
        },
    )
