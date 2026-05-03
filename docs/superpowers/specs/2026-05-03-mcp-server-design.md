# MCP Server Design

**Date:** 2026-05-03  
**Status:** Approved

## Overview

A standalone FastMCP server that exposes the `folk-mem-zero` memory layer as MCP tools over SSE transport. Agents connect to it and use memory operations (add, search, get, list, update, delete, history, reset) as first-class tools.

## Architecture

The MCP server is a separate process from the existing FastAPI REST server. It directly instantiates `AsyncMemory` using the existing `create_memory()` factory from `app/dependencies.py` and `Settings` from `app/config.py`. No network hop — memory operations run in-process.

```
app/
  mcp/
    __init__.py
    server.py      ← FastMCP app, all tool definitions, entrypoint
```

The only new dependency is `fastmcp` added to `pyproject.toml`. No new config classes are needed.

## Tools

All 9 memory operations are exposed. Scoping parameters (`user_id`, `agent_id`, `run_id`) are optional strings on each tool call. At least one scope param is required for tools that operate on a collection of memories; single-memory tools only need `memory_id`.

| Tool | Required params | Optional params |
|---|---|---|
| `add_memory` | `messages` (list of role/content dicts), at least one of `user_id`/`agent_id`/`run_id` | `user_id`, `agent_id`, `run_id`, `metadata`, `infer` |
| `search_memories` | `query`, at least one of `user_id`/`agent_id`/`run_id` | `user_id`, `agent_id`, `run_id`, `top_k`, `threshold` |
| `get_memory` | `memory_id` | — |
| `list_memories` | — | `user_id`, `agent_id`, `run_id`, `top_k` |
| `update_memory` | `memory_id`, `data` | `metadata` |
| `delete_memory` | `memory_id` | — |
| `delete_all_memories` | at least one of `user_id`/`agent_id`/`run_id` | `user_id`, `agent_id`, `run_id` |
| `get_memory_history` | `memory_id` | — |
| `reset_memory` | — | — |

### Scoping conventions (documented in tool docstrings)

- `user_id`: identifies an end-user's memory namespace
- `agent_id`: identifies an agent's own memory namespace
- `run_id`: identifies a specific conversation/session namespace
- At least one of the three is required for `add_memory`, `search_memories`, `list_memories`, `delete_all_memories`
- `reset_memory` wipes all memories across all scopes — docstring warns explicitly

### `add_memory` — `messages` format

```json
[
  {"role": "user", "content": "I prefer dark mode"},
  {"role": "assistant", "content": "Noted, I'll remember that."}
]
```

`infer=True` (default) lets the LLM extract discrete facts from the conversation. Set `infer=False` to store the raw messages as-is.

## Transport & Entrypoint

- Transport: SSE
- Default host: `0.0.0.0`
- Default port: `8001` (configurable via `MCP_PORT` env var / `Settings.mcp_port`)
- Agent connection URL: `http://localhost:8001/sse`

Run the server:

```bash
uv run python -m app.mcp.server
```

No authentication — assumed to run in a trusted network environment, consistent with the existing FastAPI server.

## What is not in scope

- Auth/API keys on the MCP server
- Streaming responses for search results
- MCP resources or prompts (tools only)
