"""Pydantic state schema and structured‐output models for every agent node."""

from __future__ import annotations

from typing import Annotated, Literal, Optional

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════════════════════════
# Graph State  (Pydantic BaseModel – LangGraph compatible)
# ═══════════════════════════════════════════════════════════════════════════════

class AgentState(BaseModel):
    """Shared state that flows through every node in the graph."""

    # Message history (uses LangGraph's built‑in add_messages reducer)
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)

    # ── Clarity Agent ─────────────────────────────────────────────────────
    user_query: str = Field(default="", description="Raw user query text")
    clarity_status: Literal["pending", "clear", "needs_clarification"] = Field(
        default="pending",
        description="Result of the Clarity Agent analysis",
    )
    clarification_question: str = Field(
        default="",
        description="Question to ask user when clarification is needed",
    )

    # ── Research Agent ────────────────────────────────────────────────────
    research_findings: str = Field(
        default="",
        description="Accumulated research findings",
    )
    confidence_score: float = Field(
        default=0.0,
        description="Research confidence score (0‑10)",
    )

    # ── Validator Agent ───────────────────────────────────────────────────
    validation_result: Literal["pending", "sufficient", "insufficient"] = Field(
        default="pending",
        description="Validator's assessment of research quality",
    )
    validation_attempts: int = Field(
        default=0,
        description="Number of validation loop iterations so far",
    )

    # ── Synthesis Agent ───────────────────────────────────────────────────
    final_response: str = Field(
        default="",
        description="Final user‑facing synthesised answer",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Structured Outputs  (returned by each agent via with_structured_output)
# ═══════════════════════════════════════════════════════════════════════════════

class ClarityOutput(BaseModel):
    """Structured output from the Clarity Agent."""

    clarity_status: Literal["clear", "needs_clarification"] = Field(
        description="Whether the query is clear enough to research",
    )
    reason: str = Field(
        description="Short explanation of the decision",
    )
    clarification_question: Optional[str] = Field(
        default=None,
        description="Question to pose to the user if clarification is needed",
    )


class ResearchOutput(BaseModel):
    """Structured output from the Research Agent."""

    findings: str = Field(
        description="Detailed research findings about the company / query",
    )
    confidence_score: float = Field(
        ge=0,
        le=10,
        description="Confidence in the completeness of the findings (0‑10)",
    )
    sources: list[str] = Field(
        default_factory=list,
        description="List of source references",
    )


class ValidationOutput(BaseModel):
    """Structured output from the Validator Agent."""

    validation_result: Literal["sufficient", "insufficient"] = Field(
        description="Whether current research is sufficient to answer the query",
    )
    reason: str = Field(
        description="Explanation of the validation decision",
    )
    suggestions: Optional[str] = Field(
        default=None,
        description="Suggestions for improving the research (when insufficient)",
    )


class SynthesisOutput(BaseModel):
    """Structured output from the Synthesis Agent."""

    summary: str = Field(
        description="Coherent, user‑friendly summary answering the query",
    )
    key_points: list[str] = Field(
        default_factory=list,
        description="Bullet‑point key takeaways",
    )
