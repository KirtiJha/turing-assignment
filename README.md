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

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | Your Groq API key |
| `GROQ_MODEL_NAME` | Model name (default: `gpt-oss-20b`) |
| `MONGODB_URI` | MongoDB connection string |
| `MONGODB_DB_NAME` | Database name (default: `multi_agent_db`) |
| `TAVILY_API_KEY` | Tavily API key for web search |
| `TAVILY_MCP_URL` | Tavily MCP server URL |

### 3. MongoDB

Ensure your MongoDB Atlas cluster (or local instance) is reachable from
the URI you configured. The system will create collections automatically.

## Running

### CLI (local mode — runs the graph in-process)

```bash
python run_cli.py
```

### CLI (API mode — connects to FastAPI server)

```bash
# Terminal 1: start the server
python run_server.py

# Terminal 2: start the CLI client
python run_cli.py --api
```

### FastAPI Server only

```bash
python run_server.py
# Server runs on http://0.0.0.0:8000
# Docs at http://0.0.0.0:8000/docs
```

## CLI Commands

| Command | Description |
|---|---|
| `/quit` | Exit the CLI |
| `/new` | Start a new conversation thread |
| `/history` | Show conversation history |

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/chat` | Send a message (SSE stream) |
| `POST` | `/chat/resume` | Resume after interrupt (SSE stream) |
| `GET` | `/history/{user_id}` | Get conversation history |
| `POST` | `/thread/new` | Create a new thread |

### Example: `/chat` request

```json
{
  "user_id": "user123",
  "message": "What are the latest developments at Tesla?",
  "thread_id": "user123"
}
```

The response is a Server-Sent Events stream with events:
- `update` — intermediate node outputs
- `interrupt` — clarification needed (human-in-the-loop)
- `done` — final synthesised response
- `error` — error details

## Key Design Decisions

1. **Command-based routing** — all edges use `langgraph.types.Command`
2. **Pydantic state** — `AgentState` extends `BaseModel` with typed fields
3. **Structured LLM output** — every agent uses `with_structured_output()`
4. **Thread = User** — `thread_id` defaults to `user_id` for multi-user isolation
5. **MongoDB persistence** — `AsyncMongoDBSaver` checkpoints state across restarts
6. **SSE streaming** — real-time updates via `sse-starlette`
7. **Tavily MCP** — web search via remote MCP server (Streamable HTTP transport)
