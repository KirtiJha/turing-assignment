"""Synthesis Agent – produces the final user‑facing response.

Always routes to ``END`` (the graph terminates after this node).
"""

from __future__ import annotations

import logging
from typing import Literal

from langchain_core.messages import AIMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.types import Command

from app.config import GROQ_API_KEY, GROQ_MODEL_NAME
from app.models.state import AgentState, SynthesisOutput

logger = logging.getLogger(__name__)

# ── LLM ──────────────────────────────────────────────────────────────────────
_llm = ChatGroq(
    model=GROQ_MODEL_NAME,
    api_key=GROQ_API_KEY,
    temperature=0.3,
)

_structured_llm = _llm.with_structured_output(SynthesisOutput)

SYSTEM_PROMPT = """\
You are the Synthesis Agent. Create a well‑structured, user‑friendly summary
from the research findings provided.

Guidelines:
1. Write in a clear, professional tone.
2. Structure the response with logical sections.
3. Highlight the most important information first.
4. Use bullet points or numbered lists for key takeaways.
5. If some data was uncertain or missing, note that transparently.
6. Maintain context from the full conversation history.
7. End with a brief note inviting follow‑up questions.

Respond with the structured output only.
"""


async def synthesis_node(
    state: AgentState,
) -> Command[Literal["__end__"]]:
    """Synthesise research into a final response and terminate the graph."""

    prompt_messages = [SystemMessage(content=SYSTEM_PROMPT)]

    # Inject full conversation history for multi‑turn context
    for msg in state.messages:
        prompt_messages.append(msg)

    prompt_messages.append(
        SystemMessage(
            content=(
                f"## Research Findings to Synthesise\n{state.research_findings}\n\n"
                f"## Confidence Score\n{state.confidence_score}/10\n\n"
                f"## Validation Result\n{state.validation_result}"
            )
        )
    )

    result: SynthesisOutput = await _structured_llm.ainvoke(prompt_messages)
    logger.info("Synthesis complete (%d key points)", len(result.key_points))

    # Format the final answer
    key_points_md = "\n".join(f"• {pt}" for pt in result.key_points)
    final_text = f"{result.summary}\n\n**Key Takeaways:**\n{key_points_md}"

    return Command(
        goto="__end__",
        update={
            "final_response": final_text,
            "messages": [AIMessage(content=final_text)],
        },
    )
