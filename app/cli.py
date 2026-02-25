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
from app.config import LOG_LEVEL  # noqa: E402 (imported here to keep block self-contained)

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.WARNING),
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
)
# Silence noisy third-party HTTP / MCP loggers regardless of app log level
for _quiet in ("httpx", "httpcore", "mcp", "hpack", "urllib3"):
    logging.getLogger(_quiet).setLevel(logging.WARNING)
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
        "[dim]Commands:  /quit  /new  /history  /threads  /switch <id>  /mode [local|api][/]\n"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Local graph mode (runs the graph in‑process, no server needed)
# ═══════════════════════════════════════════════════════════════════════════════

def _new_thread_id(user_id: str) -> str:
    """Generate a unique thread id in the format ``{user_id}_{uuid8}``."""
    import uuid
    return f"{user_id}_{uuid.uuid4().hex[:8]}"


async def _run_local():
    """Run the agent graph directly in‑process."""
    from app.graph.workflow import get_graph, close_checkpointer, list_threads

    graph = get_graph()
    session = PromptSession(history=InMemoryHistory())
    user_id = "cli_user"
    thread_id = _new_thread_id(user_id)
    config = {"configurable": {"thread_id": thread_id}}

    _print_banner()
    console.print("[green]Mode: local (in‑process graph)[/]\n")

    while True:
        try:
            user_input = await asyncio.to_thread(
                session.prompt, "You ▸ "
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
            thread_id = _new_thread_id(user_id)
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
        if user_input.lower() == "/threads":
            threads = list_threads(user_id)
            if threads:
                console.print("[bold]Your threads:[/]")
                for i, t in enumerate(threads, 1):
                    marker = " [green](active)[/]" if t["thread_id"] == thread_id else ""
                    console.print(f"  {i}. [cyan]{t['thread_id']}[/]{marker}")
            else:
                console.print("[dim]No threads found.[/]")
            console.print()
            continue

        if user_input.lower().startswith("/switch"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                # No argument – show numbered list and let user pick
                threads = list_threads(user_id)
                if not threads:
                    console.print("[dim]No threads to switch to.[/]\n")
                    continue
                console.print("[bold]Pick a thread:[/]")
                for i, t in enumerate(threads, 1):
                    marker = " [green](active)[/]" if t["thread_id"] == thread_id else ""
                    console.print(f"  {i}. [cyan]{t['thread_id']}[/]{marker}")
                try:
                    choice = await asyncio.to_thread(
                        session.prompt, "Thread # ▸ "
                    )
                    idx = int(choice.strip()) - 1
                    if 0 <= idx < len(threads):
                        thread_id = threads[idx]["thread_id"]
                        config = {"configurable": {"thread_id": thread_id}}
                        console.print(f"[yellow]Switched to thread: {thread_id}[/]\n")
                    else:
                        console.print("[red]Invalid selection.[/]\n")
                except (ValueError, EOFError, KeyboardInterrupt):
                    console.print("[red]Cancelled.[/]\n")
                continue
            else:
                target = parts[1].strip()
                # Allow picking by number if it's a digit
                threads = list_threads(user_id)
                if target.isdigit():
                    idx = int(target) - 1
                    if 0 <= idx < len(threads):
                        target = threads[idx]["thread_id"]
                    else:
                        console.print("[red]Invalid thread number.[/]\n")
                        continue
                # Verify thread exists
                known_ids = {t["thread_id"] for t in threads}
                if target not in known_ids:
                    console.print(f"[red]Thread '{target}' not found.[/]\n")
                    continue
                thread_id = target
                config = {"configurable": {"thread_id": thread_id}}
                console.print(f"[yellow]Switched to thread: {thread_id}[/]\n")
                continue
        # Catch-all: reject any unrecognised /command
        if user_input.startswith("/"):
            console.print(
                f"[red]Unknown command:[/] {user_input.split()[0]}\n"
                "[dim]Available: /quit  /new  /history  /threads  /switch[/]\n"
            )
            continue
        # ── Run the graph ────────────────────────────────────────────────
        # Reset per-turn state so previous query's scores don't leak
        input_data = {
            "messages": [HumanMessage(content=user_input)],
            "user_query": user_input,
            "clarity_status": "pending",
            "research_findings": "",
            "confidence_score": 0.0,
            "validation_result": "pending",
            "validation_attempts": 0,
            "final_response": "",
            "clarification_question": "",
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

    # Graceful cleanup
    close_checkpointer()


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
            session.prompt, "Your answer ▸ "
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
    thread_id = _new_thread_id(user_id)

    _print_banner()
    console.print(f"[green]Mode: API client → {base_url}[/]\n")

    async with httpx.AsyncClient(timeout=120) as client:
        while True:
            try:
                user_input = await asyncio.to_thread(
                    session.prompt, "You ▸ "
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
            if user_input.lower() == "/threads":
                resp = await client.get(
                    f"{base_url}/threads/{user_id}"
                )
                threads = resp.json().get("threads", [])
                if threads:
                    console.print("[bold]Your threads:[/]")
                    for i, t in enumerate(threads, 1):
                        tid = t["thread_id"]
                        marker = " [green](active)[/]" if tid == thread_id else ""
                        console.print(f"  {i}. [cyan]{tid}[/]{marker}")
                else:
                    console.print("[dim]No threads found.[/]")
                console.print()
                continue

            if user_input.lower().startswith("/switch"):
                # Fetch available threads
                resp = await client.get(f"{base_url}/threads/{user_id}")
                threads = resp.json().get("threads", [])
                if not threads:
                    console.print("[dim]No threads to switch to.[/]\n")
                    continue

                parts = user_input.split(maxsplit=1)
                if len(parts) < 2 or not parts[1].strip():
                    console.print("[bold]Pick a thread:[/]")
                    for i, t in enumerate(threads, 1):
                        tid = t["thread_id"]
                        marker = " [green](active)[/]" if tid == thread_id else ""
                        console.print(f"  {i}. [cyan]{tid}[/]{marker}")
                    try:
                        choice = await asyncio.to_thread(
                            session.prompt, "Thread # ▸ "
                        )
                        idx = int(choice.strip()) - 1
                        if 0 <= idx < len(threads):
                            thread_id = threads[idx]["thread_id"]
                            console.print(f"[yellow]Switched to thread: {thread_id}[/]\n")
                        else:
                            console.print("[red]Invalid selection.[/]\n")
                    except (ValueError, EOFError, KeyboardInterrupt):
                        console.print("[red]Cancelled.[/]\n")
                    continue
                else:
                    target = parts[1].strip()
                    if target.isdigit():
                        idx = int(target) - 1
                        if 0 <= idx < len(threads):
                            target = threads[idx]["thread_id"]
                        else:
                            console.print("[red]Invalid thread number.[/]\n")
                            continue
                    known_ids = {t["thread_id"] for t in threads}
                    if target not in known_ids:
                        console.print(f"[red]Thread '{target}' not found.[/]\n")
                        continue
                    thread_id = target
                    console.print(f"[yellow]Switched to thread: {thread_id}[/]\n")
                    continue

            # Catch-all: reject any unrecognised /command
            if user_input.startswith("/"):
                console.print(
                    f"[red]Unknown command:[/] {user_input.split()[0]}\n"
                    "[dim]Available: /quit  /new  /history  /threads  /switch[/]\n"
                )
                continue

            # ── Send message via SSE ─────────────────────────────────────
            payload = {
                "user_id": user_id,
                "message": user_input,
                "thread_id": thread_id,
            }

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
                        # Capture thread_id from the server's first event
                        if isinstance(data, dict) and "thread_id" in data:
                            thread_id = data["thread_id"]
                        else:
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
            session.prompt, "Your answer ▸ "
        )
    except (EOFError, KeyboardInterrupt):
        return

    clarification = clarification.strip()
    if not clarification:
        return

    payload = {
        "user_id": user_id,
        "clarification": clarification,
        "thread_id": thread_id,
    }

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

        python -m app.cli              # local mode (default, single process)
        python -m app.cli --api        # auto-starts the server + CLI client
        python -m app.cli --api --url http://host:port  # connect to remote server
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Multi‑Agent Company Research CLI"
    )
    parser.add_argument(
        "--api",
        action="store_true",
        help="Run in API mode (auto-starts the server unless --url is given)",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Base URL of an already-running server (skips auto-start)",
    )
    args = parser.parse_args()

    if args.api:
        base_url = args.url or "http://localhost:8000"
        if args.url is None:
            # No external URL given → start the server in a background thread
            _start_embedded_server()
        asyncio.run(_run_api(base_url))
    else:
        asyncio.run(_run_local())


def _start_embedded_server():
    """Launch the FastAPI server on a background daemon thread.

    The thread is marked *daemon* so it is terminated automatically
    when the main CLI process exits — no manual cleanup needed.
    """
    import threading
    import time
    import uvicorn
    from app.config import HOST, PORT

    def _run():
        uvicorn.run(
            "app.server:app",
            host=HOST,
            port=PORT,
            log_level="warning",  # quieter than the CLI's own logging
        )

    t = threading.Thread(target=_run, daemon=True)
    t.start()

    # Give the server a moment to bind the port
    console.print("[dim]Starting embedded server…[/]")
    time.sleep(2)


if __name__ == "__main__":
    main()
