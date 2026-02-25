"""Interactive CLI for testing the multi‑agent company research system.

Uses ``rich`` for pretty output and ``prompt_toolkit`` for input, with
proper handling of human‑in‑the‑loop interrupts.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage
from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory
from rich.console import Console
from rich.logging import RichHandler
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
)
logger = logging.getLogger(__name__)

console = Console()


# ═══════════════════════════════════════════════════════════════════════════════
# CLI mode selector
# ═══════════════════════════════════════════════════════════════════════════════

def _print_banner():
    console.print(
        Panel.fit(
            "[bold cyan]Multi‑Agent Company Research System[/]\n"
            "[dim]Powered by LangGraph • Groq • Tavily MCP[/]",
            border_style="cyan",
        )
    )
    console.print(
        "[dim]Commands:  /quit  /new  /history  /mode [local|api][/]\n"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Local graph mode (runs the graph in‑process, no server needed)
# ═══════════════════════════════════════════════════════════════════════════════

async def _run_local():
    """Run the agent graph directly in‑process."""
    from app.graph.workflow import get_graph

    graph = await get_graph()
    session = PromptSession(history=InMemoryHistory())
    user_id = "cli_user"
    thread_id = user_id
    config = {"configurable": {"thread_id": thread_id}}

    _print_banner()
    console.print("[green]Mode: local (in‑process graph)[/]\n")

    while True:
        try:
            user_input = await asyncio.to_thread(
                session.prompt, "[bold green]You ▸ [/] "
            )
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/]")
            break

        user_input = user_input.strip()
        if not user_input:
            continue

        if user_input.lower() == "/quit":
            console.print("[dim]Goodbye![/]")
            break

        if user_input.lower() == "/new":
            import uuid
            thread_id = f"{user_id}_{uuid.uuid4().hex[:8]}"
            config = {"configurable": {"thread_id": thread_id}}
            console.print(f"[yellow]New thread: {thread_id}[/]\n")
            continue

        if user_input.lower() == "/history":
            snapshot = await graph.aget_state(config)
            if snapshot.values:
                for msg in snapshot.values.get("messages", []):
                    role = getattr(msg, "type", "unknown")
                    prefix = "[green]You[/]" if role == "human" else "[cyan]Agent[/]"
                    console.print(f"  {prefix}: {msg.content[:120]}")
            else:
                console.print("[dim]No history yet.[/]")
            console.print()
            continue

        # ── Run the graph ────────────────────────────────────────────────
        input_data = {
            "messages": [HumanMessage(content=user_input)],
            "user_query": user_input,
        }

        console.print("[dim]Processing…[/]")

        try:
            async for chunk in graph.astream(
                input_data, config=config, stream_mode="updates"
            ):
                _render_update(chunk)

            # Check for interrupt
            snapshot = await graph.aget_state(config)
            if snapshot.next:
                await _handle_interrupt(graph, snapshot, config, session)

        except Exception as exc:
            console.print(f"[red]Error: {exc}[/]")
            logger.exception("Graph execution error")

        console.print()


def _render_update(chunk: dict):
    """Pretty‑print a stream update chunk."""
    for node_name, node_output in chunk.items():
        if isinstance(node_output, dict):
            msgs = node_output.get("messages", [])
            for msg in msgs:
                content = msg.content if hasattr(msg, "content") else str(msg)
                if isinstance(msg, AIMessage):
                    console.print(
                        Panel(
                            Markdown(content),
                            title=f"[bold cyan]{node_name}[/]",
                            border_style="cyan",
                            expand=False,
                        )
                    )

            # Show final response if present
            final = node_output.get("final_response")
            if final:
                console.print(
                    Panel(
                        Markdown(final),
                        title="[bold green]Final Response[/]",
                        border_style="green",
                    )
                )


async def _handle_interrupt(graph, snapshot, config, session):
    """Handle a human‑in‑the‑loop interrupt from the Clarity Agent."""
    interrupt_data = None
    if snapshot.tasks:
        for task in snapshot.tasks:
            if hasattr(task, "interrupts") and task.interrupts:
                interrupt_data = task.interrupts[0].value
                break

    question = "Please provide clarification:"
    if isinstance(interrupt_data, dict):
        question = interrupt_data.get("question", question)
        reason = interrupt_data.get("reason", "")
        if reason:
            console.print(f"[yellow]Reason: {reason}[/]")

    console.print(
        Panel(
            f"[bold yellow]{question}[/]",
            title="Clarification Needed",
            border_style="yellow",
        )
    )

    try:
        clarification = await asyncio.to_thread(
            session.prompt, "[bold yellow]Your answer ▸ [/] "
        )
    except (EOFError, KeyboardInterrupt):
        return

    clarification = clarification.strip()
    if not clarification:
        return

    from langgraph.types import Command

    console.print("[dim]Resuming with your clarification…[/]")
    async for chunk in graph.astream(
        Command(resume=clarification),
        config=config,
        stream_mode="updates",
    ):
        _render_update(chunk)

    # Check if there's another interrupt (unlikely but possible)
    snapshot = await graph.aget_state(config)
    if snapshot.next:
        await _handle_interrupt(graph, snapshot, config, session)


# ═══════════════════════════════════════════════════════════════════════════════
# API client mode (talks to the FastAPI server via SSE)
# ═══════════════════════════════════════════════════════════════════════════════

async def _run_api(base_url: str = "http://localhost:8000"):
    """Run the CLI as a client to the FastAPI server."""
    import httpx

    session = PromptSession(history=InMemoryHistory())
    user_id = "cli_user"
    thread_id: Optional[str] = None

    _print_banner()
    console.print(f"[green]Mode: API client → {base_url}[/]\n")

    async with httpx.AsyncClient(timeout=120) as client:
        while True:
            try:
                user_input = await asyncio.to_thread(
                    session.prompt, "[bold green]You ▸ [/] "
                )
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Goodbye![/]")
                break

            user_input = user_input.strip()
            if not user_input:
                continue

            if user_input.lower() == "/quit":
                console.print("[dim]Goodbye![/]")
                break

            if user_input.lower() == "/new":
                resp = await client.post(
                    f"{base_url}/thread/new",
                    params={"user_id": user_id},
                )
                data = resp.json()
                thread_id = data["thread_id"]
                console.print(f"[yellow]New thread: {thread_id}[/]\n")
                continue

            if user_input.lower() == "/history":
                resp = await client.get(
                    f"{base_url}/history/{user_id}",
                    params={"thread_id": thread_id} if thread_id else {},
                )
                for msg in resp.json().get("messages", []):
                    role_color = "green" if msg["role"] == "human" else "cyan"
                    console.print(
                        f"  [{role_color}]{msg['role']}[/]: {msg['content'][:120]}"
                    )
                console.print()
                continue

            # ── Send message via SSE ─────────────────────────────────────
            payload = {
                "user_id": user_id,
                "message": user_input,
            }
            if thread_id:
                payload["thread_id"] = thread_id

            console.print("[dim]Processing…[/]")

            needs_resume = False
            interrupt_info = None

            async with client.stream(
                "POST", f"{base_url}/chat", json=payload
            ) as resp:
                buffer = ""
                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                        try:
                            data = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        _render_sse_event(data, line)
                    elif line.startswith("event:"):
                        event_type = line[6:].strip()
                        if event_type == "interrupt":
                            needs_resume = True

            # Handle interrupt from SSE
            if needs_resume:
                await _handle_api_interrupt(
                    client, base_url, user_id, thread_id, session
                )

            console.print()


def _render_sse_event(data: dict, raw_line: str):
    """Render an SSE event from the server."""
    if "final_response" in data and data["final_response"]:
        console.print(
            Panel(
                Markdown(data["final_response"]),
                title="[bold green]Final Response[/]",
                border_style="green",
            )
        )
    elif "interrupt_data" in data:
        idata = data.get("interrupt_data", {})
        if isinstance(idata, dict):
            q = idata.get("question", "Please clarify:")
            console.print(
                Panel(
                    f"[bold yellow]{q}[/]",
                    title="Clarification Needed",
                    border_style="yellow",
                )
            )
    elif isinstance(data, dict):
        # Generic update – show node messages
        for node_name, node_output in data.items():
            if isinstance(node_output, dict):
                for msg in node_output.get("messages", []):
                    content = msg if isinstance(msg, str) else str(msg)
                    console.print(f"  [cyan]{node_name}[/]: {content[:200]}")


async def _handle_api_interrupt(client, base_url, user_id, thread_id, session):
    """Prompt user for clarification and resume via API."""
    try:
        clarification = await asyncio.to_thread(
            session.prompt, "[bold yellow]Your answer ▸ [/] "
        )
    except (EOFError, KeyboardInterrupt):
        return

    clarification = clarification.strip()
    if not clarification:
        return

    payload = {
        "user_id": user_id,
        "clarification": clarification,
    }
    if thread_id:
        payload["thread_id"] = thread_id

    console.print("[dim]Resuming…[/]")

    async with client.stream(
        "POST", f"{base_url}/chat/resume", json=payload
    ) as resp:
        async for raw_line in resp.aiter_lines():
            line = raw_line.strip()
            if line.startswith("data:"):
                data_str = line[5:].strip()
                try:
                    data = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                _render_sse_event(data, line)


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    """CLI entry point.

    Usage::

        python -m app.cli              # local mode (default)
        python -m app.cli --api        # API client mode
        python -m app.cli --api --url http://host:port
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Multi‑Agent Company Research CLI"
    )
    parser.add_argument(
        "--api",
        action="store_true",
        help="Connect to the FastAPI server instead of running locally",
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="Base URL for the FastAPI server (only with --api)",
    )
    args = parser.parse_args()

    if args.api:
        asyncio.run(_run_api(args.url))
    else:
        asyncio.run(_run_local())


if __name__ == "__main__":
    main()
