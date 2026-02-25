"""Clarity Agent – analyses whether a user query is clear and specific enough.

Returns a ``Command`` that routes to **research_agent** (if clear) or triggers
a human‑in‑the‑loop *interrupt* when clarification is needed.
"""

from __future__ import annotations

import logging
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.types import Command, interrupt

from app.config import GROQ_API_KEY, GROQ_MODEL_NAME
from app.models.state import AgentState, ClarityOutput

logger = logging.getLogger(__name__)

# ── LLM with structured output ───────────────────────────────────────────────
_llm = ChatGroq(
    model=GROQ_MODEL_NAME,
    api_key=GROQ_API_KEY,
    temperature=0,
)

_structured_llm = _llm.with_structured_output(ClarityOutput)

SYSTEM_PROMPT = """\
You are the Clarity Agent. Your job is to decide whether the user's query is
clear and specific enough to research.

Rules:
1. The query MUST mention a specific company name to be considered "clear".
2. Vague queries like "tell me about stocks" or "what's happening in tech"
   should be marked "needs_clarification".
3. Follow‑up questions that reference context from earlier messages (e.g.
   "What about their competitors?") ARE clear if a company was mentioned
   previously in the conversation.
4. If clarification is needed, provide a helpful question to ask the user.

Respond with the structured output only.
"""


async def clarity_node(
    state: AgentState,
) -> Command[Literal["research_agent"]]:
    """Analyse the latest user message for clarity and route accordingly."""

    # Build prompt from conversation history
    prompt_messages = [SystemMessage(content=SYSTEM_PROMPT)]
    for msg in state.messages:
        prompt_messages.append(msg)

    # Get structured output
    result: ClarityOutput = await _structured_llm.ainvoke(prompt_messages)
    logger.info("Clarity result: %s", result.model_dump_json())

    if result.clarity_status == "needs_clarification":
        question = result.clarification_question or "Could you please clarify your question?"

        # ── Human‑in‑the‑loop interrupt ──────────────────────────────────
        user_clarification = interrupt(
            {
                "type": "clarification_needed",
                "question": question,
                "reason": result.reason,
            }
        )

        # After resume the user's answer is in `user_clarification`
        return Command(
            goto="research_agent",
            update={
                "clarity_status": "clear",
                "clarification_question": "",
                "user_query": str(user_clarification),
                "messages": [
                    AIMessage(content=f"🔍 Clarification needed: {question}"),
                    HumanMessage(content=str(user_clarification)),
                ],
            },
        )

    # Query is clear – forward to research
    return Command(
        goto="research_agent",
        update={
            "clarity_status": "clear",
            "user_query": state.messages[-1].content if state.messages else state.user_query,
        },
    )
