"""Shared LLM factory – single place to configure ChatGroq instances.

Every agent imports from here instead of constructing its own ``ChatGroq``.
This avoids duplication and makes it trivial to swap models or tune
parameters in one place.
"""

from __future__ import annotations

from langchain_core.messages import AnyMessage, trim_messages
from langchain_groq import ChatGroq
from pydantic import BaseModel

from app.config import GROQ_API_KEY, GROQ_MODEL_NAME

# Maximum number of conversation messages forwarded to any agent LLM call.
# Keeps the context window manageable while preserving recent multi-turn
# context.  System messages injected by each agent are NOT counted here.
MAX_HISTORY_MESSAGES = 10


def get_llm(*, temperature: float = 0, **overrides) -> ChatGroq:
    """Return a configured ``ChatGroq`` instance.

    Parameters
    ----------
    temperature:
        Sampling temperature (default 0 for deterministic output).
    **overrides:
        Any extra kwargs forwarded to ``ChatGroq`` (e.g. ``max_tokens``).
    """
    defaults = dict(
        model=GROQ_MODEL_NAME,
        api_key=GROQ_API_KEY,
        temperature=temperature,
        streaming=True,
        max_tokens=8192,
    )
    defaults.update(overrides)
    return ChatGroq(**defaults)


def get_structured_llm(
    schema: type[BaseModel],
    *,
    temperature: float = 0,
    method: str = "json_mode",
    **overrides,
) -> ChatGroq:
    """Return a ``ChatGroq`` bound to a Pydantic structured‑output schema.

    Parameters
    ----------
    schema:
        The Pydantic ``BaseModel`` subclass the LLM must return.
    temperature:
        Sampling temperature.
    method:
        Structured‑output method (``"json_mode"`` avoids Groq tool‑call
        hallucinations).
    **overrides:
        Extra kwargs forwarded to ``ChatGroq``.
    """
    return get_llm(temperature=temperature, **overrides).with_structured_output(
        schema, method=method
    )


def trim_history(
    messages: list[AnyMessage],
    *,
    max_messages: int = MAX_HISTORY_MESSAGES,
) -> list[AnyMessage]:
    """Return the last *max_messages* from *messages*.

    Uses ``langchain_core.messages.trim_messages`` with ``strategy="last"``
    so the most recent conversation turns are always preserved.  The
    ``include_system=True`` flag is **not** used because agents prepend
    their own system prompt separately.
    """
    if len(messages) <= max_messages:
        return list(messages)
    return trim_messages(
        messages,
        max_tokens=max_messages,
        token_counter=len,
        strategy="last",
    )
