"""Synthesis Agent – produces the final user‑facing response.

Always routes to ``END`` (the graph terminates after this node).
"""

from __future__ import annotations

import logging
from typing import Literal

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from app.llm import get_structured_llm, trim_history
from app.models.state import AgentState, SynthesisOutput

logger = logging.getLogger(__name__)

# ── LLM with structured output ───────────────────────────────────────────────
_structured_llm = get_structured_llm(SynthesisOutput, temperature=0.3)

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

Respond with valid JSON matching this schema:
{{
  "summary": "<coherent user-friendly summary>",
  "key_points": ["<takeaway 1>", "<takeaway 2>", ...]
}}
"""


async def synthesis_node(
    state: AgentState,
    config: RunnableConfig,
) -> Command[Literal["__end__"]]:
    """Synthesise research into a final response and terminate the graph."""

    prompt_messages = [SystemMessage(content=SYSTEM_PROMPT)]

    # Inject trimmed conversation history for multi‑turn context
    for msg in trim_history(state.messages):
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

    # Config propagates callbacks / tracing
    result: SynthesisOutput = await _structured_llm.ainvoke(prompt_messages, config=config)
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
