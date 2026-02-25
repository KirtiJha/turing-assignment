# Multi-Agent Company Research System

A **LangGraph**-powered multi-agent system for company research with
streaming responses, human-in-the-loop interrupts, and persistent
multi-user conversations.

## Architecture

```
User Query
    │
    ▼
┌──────────────┐   needs_clarification   ┌────────────────────┐
│ Clarity Agent │ ─────────────────────▶  │ INTERRUPT (Human)  │
│              │                          │ Asks for clarity   │
└──────┬───────┘                          └────────┬───────────┘
       │ clear                                     │ user replies
       ▼                                           │
┌──────────────┐ ◀─────────────────────────────────┘
│Research Agent│
│ (Tavily MCP) │
└──────┬───────┘
       │
       ├─ confidence ≥ 6 ──▶ Synthesis Agent ──▶ END
       │
       ▼ confidence < 6
┌────────────────┐
│Validator Agent │
└──────┬─────────┘
       │
       ├─ sufficient ──────────▶ Synthesis Agent ──▶ END
       ├─ insufficient (< 3) ──▶ Research Agent (loop)
       └─ max attempts ────────▶ Synthesis Agent ──▶ END
```

### Agent Responsibilities

| Agent               | Role                                                                                                            | Structured Output  |
| ------------------- | --------------------------------------------------------------------------------------------------------------- | ------------------ |
| **Clarity Agent**   | Checks if the query is specific enough; triggers a human-in-the-loop `interrupt()` when clarification is needed | `ClarityOutput`    |
| **Research Agent**  | Runs a Tavily MCP web search and compiles findings with a confidence score (0–10)                               | `ResearchOutput`   |
| **Validator Agent** | Reviews research quality; loops back to Research Agent up to 3× if insufficient                                 | `ValidationOutput` |
| **Synthesis Agent** | Produces the final user-facing summary with key takeaways; routes to `END`                                      | `SynthesisOutput`  |

### Routing

All inter-node edges use `langgraph.types.Command`. The only explicit edge
in the graph definition is `START → clarity_agent`; everything else is
decided at runtime by the `Command` returned from each agent node.

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

| Variable          | Description                               |
| ----------------- | ----------------------------------------- |
| `GROQ_API_KEY`    | Your Groq API key                         |
| `GROQ_MODEL_NAME` | Model name (default: `gpt-oss-20b`)       |
| `MONGODB_URI`     | MongoDB connection string                 |
| `MONGODB_DB_NAME` | Database name (default: `multi_agent_db`) |
| `TAVILY_API_KEY`  | Tavily API key for web search             |
| `TAVILY_MCP_URL`  | Tavily MCP server URL                     |

### 3. MongoDB

Ensure your MongoDB Atlas cluster (or local instance) is reachable from
the URI you configured. The system will create collections automatically.

## Running

### CLI (local mode — single process, no server)

```bash
python run_cli.py
```

### CLI (API mode — auto-starts the server in the background)

```bash
python run_cli.py --api
```

This starts the FastAPI server on a background thread and connects the
CLI client to it — **single command, single terminal**.

### CLI (connect to a remote / already-running server)

```bash
# Terminal 1: start the server separately (optional)
python run_server.py

# Terminal 2: point the CLI at it
python run_cli.py --api --url http://host:port
```

### FastAPI Server only

```bash
python run_server.py
# Server runs on http://0.0.0.0:8000
# Docs at http://0.0.0.0:8000/docs
```

## CLI Commands

| Command        | Description                                      |
| -------------- | ------------------------------------------------ |
| `/quit`        | Exit the CLI                                     |
| `/new`         | Start a new conversation thread                  |
| `/history`     | Show conversation history for the current thread |
| `/threads`     | List all your conversation threads               |
| `/switch`      | Interactive thread picker (numbered list)        |
| `/switch <id>` | Switch to a thread by its ID or list number      |

## API Endpoints

| Method | Path                 | Description                         |
| ------ | -------------------- | ----------------------------------- |
| `GET`  | `/health`            | Health check                        |
| `POST` | `/chat`              | Send a message (SSE stream)         |
| `POST` | `/chat/resume`       | Resume after interrupt (SSE stream) |
| `GET`  | `/history/{user_id}` | Get conversation history            |
| `GET`  | `/threads/{user_id}` | List all threads for a user         |
| `POST` | `/thread/new`        | Create a new thread                 |

### Example: `/chat` request

```json
{
  "user_id": "user123",
  "message": "What are the latest developments at Tesla?",
  "thread_id": "user123_a1b2c3d4"
}
```

The response is a Server-Sent Events stream with events:

- `thread` — emitted first, contains the `thread_id` the server assigned
- `update` — intermediate node outputs
- `interrupt` — clarification needed (human-in-the-loop)
- `done` — final synthesised response
- `error` — error details

## Key Design Decisions

1. **Command-based routing** — all edges use `langgraph.types.Command`; the only explicit edge is `START → clarity_agent`
2. **Pydantic state** — `AgentState` extends `BaseModel` with typed fields and the `add_messages` reducer
3. **Shared LLM factory** — `app/llm.py` provides `get_llm()` and `get_structured_llm()` so model, API key, streaming, and `max_tokens` are configured in one place; agents import from there instead of constructing their own `ChatGroq`
4. **Structured LLM output** — every agent uses `with_structured_output(method="json_mode")` for reliable parsing (avoids Groq tool-call hallucinations)
5. **Context window management** — `trim_history()` in `app/llm.py` uses `langchain_core.messages.trim_messages` with `strategy="last"` to cap conversation history at 10 messages before sending to the LLM, preventing context overflow in long multi-turn sessions
6. **Thread IDs** — always `{user_id}_{uuid8}` (e.g. `cli_user_a1b2c3d4`); auto-generated on CLI startup and via `/new`. Each user can have multiple concurrent threads
7. **MongoDB persistence** — `MongoDBSaver` with `JsonPlusSerializer` stores checkpoints as human-readable JSON (not binary msgpack), backed by a **pooled** `MongoClient` (`maxPoolSize=20`)
8. **Connection pooling** — singleton `MongoClient` reused for the process lifetime; graceful shutdown closes the pool
9. **Per-turn state reset** — `validation_attempts`, `confidence_score`, and other transient fields reset on each new query to prevent stale-state leakage
10. **SSE streaming** — real-time updates via `sse-starlette` with `stream_mode="updates"`
11. **Tavily MCP** — web search via remote MCP server (Streamable HTTP transport) with API key passed as query parameter
12. **Human-in-the-loop** — `interrupt()` inside the Clarity Agent pauses the graph; `Command(resume=)` resumes it

## Assumptions

1. **Groq as LLM provider** — the system uses Groq's hosted LLM (`gpt-oss-20b`) via `langchain-groq`. A valid `GROQ_API_KEY` is required.
2. **MongoDB availability** — a reachable MongoDB instance (Atlas or local) is required for checkpoint persistence. The system creates collections automatically but does not provision the database.
3. **Tavily MCP for web search** — real-time company research relies on the remote Tavily MCP server (`https://mcp.tavily.com/mcp/`). A valid `TAVILY_API_KEY` is required.
4. **Single-user CLI** — the CLI is designed for one interactive user at a time; the user ID defaults to `cli_user`. The FastAPI server supports multiple concurrent users.
5. **No authentication on API** — the server endpoints have no auth layer; it is intended for local / trusted-network use. Production deployments should add authentication middleware.
6. **Internet connectivity** — both the Groq API and Tavily MCP require outbound HTTPS access; the system will not function behind restrictive firewalls or without connectivity.
7. **Confidence threshold = 6** — research with confidence ≥ 6 skips validation and goes straight to synthesis. This threshold is a tunable heuristic, not empirically optimised.
8. **Max 3 validation loops** — the validator will loop back to research at most 3 times before forcing synthesis with whatever data is available, to avoid infinite loops.
9. **Context window = 10 messages** — `trim_history()` keeps the last 10 messages per LLM call. Older messages are still stored in MongoDB but not sent to the model.

## Beyond Expected Deliverables

The following features go beyond the base assignment requirements:

| Feature                                    | Description                                                                                                                                                        |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **FastAPI + SSE streaming server**         | Full REST API with Server-Sent Events for real-time intermediate agent updates, interrupt events, and final responses — not just a CLI                             |
| **Multi-user thread management**           | Each user can create, list, and switch between multiple conversation threads (`/threads`, `/switch`, `/new`). Threads persist across sessions via MongoDB          |
| **Single-terminal API mode**               | `python run_cli.py --api` auto-starts an embedded uvicorn server on a daemon thread — no need to manage two terminals                                              |
| **Shared LLM factory**                     | `app/llm.py` centralises all `ChatGroq` configuration (model, API key, streaming, max_tokens) so agents import from one place instead of duplicating setup         |
| **Context window management**              | `trim_history()` uses `langchain_core.messages.trim_messages` with `strategy="last"` to cap LLM input at 10 messages, preventing context overflow in long sessions |
| **Human-readable checkpoints**             | `JsonPlusSerializer` stores MongoDB checkpoints as JSON (not binary msgpack), making debugging and manual inspection straightforward                               |
| **Connection pooling & graceful shutdown** | Singleton `MongoClient` with `maxPoolSize=20`; `close_checkpointer()` cleanly shuts down the pool on exit                                                          |
| **Per-turn state reset**                   | Transient fields (`validation_attempts`, `confidence_score`, etc.) reset before each new user message to prevent stale-state leakage across turns                  |
| **Rich CLI with prompt_toolkit**           | Syntax-highlighted output, auto-completion-ready input, and organised command help using the Rich library                                                          |
| **Structured output via `json_mode`**      | All agents use `with_structured_output(method="json_mode")` with Pydantic schemas for reliable parsing (avoids Groq tool-call hallucinations)                      |
| **Unrecognised command guard**             | Any `/`-prefixed input that doesn't match a known command is rejected with a help message instead of being sent to the agent graph                                 |

## Project Structure

```
app/
├── __init__.py
├── __main__.py          # python -m app
├── config.py            # Environment variable loader
├── llm.py               # Shared LLM factory + trim_history()
├── cli.py               # Rich/prompt_toolkit CLI (local + API modes)
├── server.py            # FastAPI + SSE streaming server
├── models/
│   └── state.py         # AgentState + structured output schemas
├── agents/
│   ├── clarity.py       # Clarity Agent (interrupt if unclear)
│   ├── research.py      # Research Agent (Tavily MCP search)
│   ├── validator.py     # Validator Agent (loop ≤ 3 times)
│   └── synthesis.py     # Synthesis Agent (final response → END)
├── graph/
│   └── workflow.py      # StateGraph builder, MongoDB checkpointer, list_threads()
└── tools/
    └── tavily_mcp.py    # Tavily MCP client (Streamable HTTP)
```
