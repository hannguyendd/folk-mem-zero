# folk-mem-zero

A fork/customization of [mem0](https://github.com/mem0ai/mem0) — an AI memory layer with async-first design, a 3-layer search pipeline, and two serving interfaces: a REST API and an MCP server.

The local `lib/mem0/` package shadows the upstream package and is the primary area of development.

## Architecture

```
folk-mem-zero/
├── lib/mem0/           # Customized mem0 library (shadows upstream)
│   ├── memory/         # Core AsyncMemory class and SQLite history
│   ├── utils/          # Scoring (3-layer search), lemmatization, factories
│   ├── configs/        # Pydantic config models
│   ├── llms/           # LLM adapters (LangChain, OpenAI, etc.)
│   ├── embeddings/     # Embedding adapters
│   └── vector_stores/  # Vector store adapters (pgvector, LangChain, etc.)
├── app/
│   ├── api/            # FastAPI REST server (port 8000)
│   ├── mcp/            # FastMCP server (port 8001)
│   ├── config.py       # Pydantic settings (from .env)
│   └── dependencies.py # Wires LLM + embedder + vector store → AsyncMemory
└── tests/
```

### Search pipeline

Every search combines three signals:

1. **Semantic** — vector cosine similarity
2. **BM25** — keyword search on lemmatized text
3. **Entity boost** — named entities in the query are looked up in a separate `{collection}_entities` collection; linked memories get a score bump

Scoring logic lives in `lib/mem0/utils/scoring.py`.

### Memory scoping

Every operation requires at least one of `user_id`, `agent_id`, or `run_id`. These scope memories to a specific user, agent, or session.

## Setup

**Prerequisites:** Python 3.12, [uv](https://docs.astral.sh/uv/)

```bash
# Install dependencies
uv sync

# Copy env file and fill in values
cp .env.example .env
```

### Environment variables

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | Required. OpenAI API key |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Override for compatible endpoints |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `OPENAI_LLM_MODEL` | `gpt-4o` | LLM for memory extraction |
| `PGVECTOR_CONNECTION` | `postgresql+psycopg://postgres:password@localhost:5432/vectordb` | Postgres connection string |
| `PGVECTOR_COLLECTION_NAME` | `mem0_local` | Vector store collection name |
| `HISTORY_DB_PATH` | `~/.mem0/history.db` | SQLite path for operation history |
| `MCP_PORT` | `8001` | MCP server port |

## Running

### With Docker Compose (recommended)

Starts pgvector, the REST API, and the MCP server:

```bash
docker compose up
```

Services:
- REST API: `http://localhost:8000`
- MCP server: `http://localhost:8001`

### Locally

Start pgvector first (or point `PGVECTOR_CONNECTION` at an existing instance), then:

```bash
# REST API
uv run uvicorn app.api.main:app --reload

# MCP server
uv run python app/mcp/server.py
```

## MCP Tools

The MCP server exposes these tools to any MCP-compatible client (e.g. Claude Desktop):

| Tool | Description |
|---|---|
| `add_memory` | Extract and store facts from a conversation |
| `search_memories` | Semantic + keyword + entity search |
| `get_memory` | Fetch a single memory by ID |
| `list_memories` | List all memories for a scope |
| `update_memory` | Replace a memory's content |
| `delete_memory` | Delete a single memory |
| `delete_all_memories` | Delete all memories for a scope |
| `get_memory_history` | Audit trail of ADD/UPDATE/DELETE events |
| `reset_memory` | Wipe the entire memory store |

## Development

```bash
# Run tests
uv run pytest tests/

# Run a single test
uv run pytest tests/path/to/test.py::test_name

# Lint
uv run ruff check

# Format
uv run ruff format
```

Ruff line-length is 120.
