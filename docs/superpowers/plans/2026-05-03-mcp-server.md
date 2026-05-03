# MCP Server Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone FastMCP server over SSE that exposes all 9 `AsyncMemory` operations as MCP tools.

**Architecture:** A new `app/mcp/server.py` module instantiates `AsyncMemory` at startup via the existing `create_memory()` factory, registers 9 tools with clear docstrings, and runs as an SSE server on a configurable port. No new abstractions — the tools are thin async wrappers over `AsyncMemory` methods.

**Tech Stack:** `fastmcp`, `pytest`, `unittest.mock` (already in dev deps)

---

### Task 1: Add `fastmcp` dependency and `mcp_port` setting

**Files:**
- Modify: `pyproject.toml`
- Modify: `app/config.py`

- [ ] **Step 1: Add `fastmcp` to `pyproject.toml`**

In `pyproject.toml`, add `"fastmcp>=2.0.0"` to the `dependencies` list:

```toml
dependencies = [
    "boto3>=1.43.1",
    "fastapi>=0.115.0",
    "fastmcp>=2.0.0",
    "langchain>=1.2.17",
    "langchain-aws>=1.4.5",
    "langchain-community>=0.4.1",
    "langchain-openai>=1.2.1",
    "langchain-postgres>=0.0.17",
    "pydantic",
    "pydantic-settings>=2.0.0",
    "sqlalchemy>=2.0.49",
    "uvicorn[standard]>=0.30.0",
]
```

- [ ] **Step 2: Add `mcp_port` to `Settings`**

In `app/config.py`, add `mcp_port: int = 8001` after `history_db_path`:

```python
class Settings(BaseSettings):
    # OpenAI configuration
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str
    openai_embedding_model: str = "text-embedding-3-small"
    openai_llm_model: str = "gpt-4o"

    # PostgreSQL configuration
    pgvector_connection: str = "postgresql+psycopg://postgres:password@localhost:5432/vectordb"
    pgvector_collection_name: str = "mem0_local"

    # SQLite configuration
    history_db_path: str = _DEFAULT_HISTORY_DB_PATH

    # MCP server configuration
    mcp_port: int = 8001

    # Amazon S3 configuration
    s3_vector_bucket_name: str | None = None
    s3_vector_index_name: str | None = None
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_region: str = "us-east-1"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
```

- [ ] **Step 3: Install the new dependency**

```bash
uv sync
```

Expected: resolves and installs `fastmcp` and its dependencies with no errors.

- [ ] **Step 4: Verify `mcp_port` is readable**

```bash
uv run python -c "from app.config import get_settings; s = get_settings(); print(s.mcp_port)"
```

Expected output: `8001`

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml uv.lock app/config.py
git commit -m "feat: add fastmcp dependency and mcp_port setting"
```

---

### Task 2: Create the MCP server module skeleton

**Files:**
- Create: `app/mcp/__init__.py`
- Create: `app/mcp/server.py`

- [ ] **Step 1: Write a failing test for module import**

Create `tests/mcp/__init__.py` (empty file), then create `tests/mcp/test_server.py`:

```python
def test_mcp_module_imports():
    import app.mcp.server as srv
    assert hasattr(srv, "mcp")
    assert hasattr(srv, "memory")
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/mcp/test_server.py::test_mcp_module_imports -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'app.mcp'`

- [ ] **Step 3: Create `app/mcp/__init__.py`**

Create an empty file at `app/mcp/__init__.py`.

- [ ] **Step 4: Create `app/mcp/server.py` skeleton**

```python
from fastmcp import FastMCP

from app.config import get_settings
from app.dependencies import create_memory

settings = get_settings()
memory = create_memory(settings)

mcp = FastMCP("folk-mem-zero")


if __name__ == "__main__":
    mcp.run(transport="sse", host="0.0.0.0", port=settings.mcp_port)
```

- [ ] **Step 5: Run test to verify it passes**

```bash
uv run pytest tests/mcp/test_server.py::test_mcp_module_imports -v
```

Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add app/mcp/__init__.py app/mcp/server.py tests/mcp/__init__.py tests/mcp/test_server.py
git commit -m "feat: add mcp server skeleton"
```

---

### Task 3: Implement `add_memory` and `search_memories` tools

**Files:**
- Modify: `app/mcp/server.py`
- Modify: `tests/mcp/test_server.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/mcp/test_server.py`:

```python
from unittest.mock import AsyncMock, patch
import pytest


@pytest.fixture
def mock_memory():
    m = AsyncMock()
    m.add = AsyncMock(return_value={"results": [{"id": "mem-1", "memory": "likes hiking"}]})
    m.search = AsyncMock(return_value={"results": [{"id": "mem-1", "memory": "likes hiking", "score": 0.95}]})
    return m


@pytest.mark.asyncio
async def test_add_memory(mock_memory):
    with patch("app.mcp.server.memory", mock_memory):
        import app.mcp.server as srv
        result = await srv.add_memory(
            messages=[{"role": "user", "content": "I like hiking"}],
            user_id="user-123",
        )
    mock_memory.add.assert_called_once_with(
        [{"role": "user", "content": "I like hiking"}],
        user_id="user-123",
        agent_id=None,
        run_id=None,
        metadata=None,
        infer=True,
    )
    assert result == {"results": [{"id": "mem-1", "memory": "likes hiking"}]}


@pytest.mark.asyncio
async def test_search_memories(mock_memory):
    with patch("app.mcp.server.memory", mock_memory):
        import app.mcp.server as srv
        result = await srv.search_memories(query="hiking", user_id="user-123")
    mock_memory.search.assert_called_once_with(
        "hiking",
        filters={"user_id": "user-123"},
        top_k=10,
        threshold=0.1,
    )
    assert result == {"results": [{"id": "mem-1", "memory": "likes hiking", "score": 0.95}]}
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/mcp/test_server.py::test_add_memory tests/mcp/test_server.py::test_search_memories -v
```

Expected: FAIL — `AttributeError: module 'app.mcp.server' has no attribute 'add_memory'`

- [ ] **Step 3: Implement `add_memory` and `search_memories` in `server.py`**

Add after `mcp = FastMCP("folk-mem-zero")`:

```python
@mcp.tool()
async def add_memory(
    messages: list[dict],
    user_id: str | None = None,
    agent_id: str | None = None,
    run_id: str | None = None,
    metadata: dict | None = None,
    infer: bool = True,
) -> dict:
    """Store memories from a conversation.

    Extracts and stores facts from a conversation into the memory system.
    Provide at least one of user_id, agent_id, or run_id to scope the memory.

    Args:
        messages: Conversation turns as a list of {"role": ..., "content": ...} dicts.
                  Roles are "user" or "assistant".
        user_id: Identifies the end-user whose memories to store (e.g. "user-123").
        agent_id: Identifies the agent whose memories to store (e.g. "agent-abc").
        run_id: Identifies a specific conversation/session (e.g. "run-xyz").
        metadata: Optional key-value pairs to attach to stored memories.
        infer: If True (default), the LLM extracts discrete facts from the conversation.
               If False, the raw messages are stored as-is.
    """
    return await memory.add(
        messages,
        user_id=user_id,
        agent_id=agent_id,
        run_id=run_id,
        metadata=metadata,
        infer=infer,
    )


@mcp.tool()
async def search_memories(
    query: str,
    user_id: str | None = None,
    agent_id: str | None = None,
    run_id: str | None = None,
    top_k: int = 10,
    threshold: float = 0.1,
) -> dict:
    """Search memories using semantic similarity.

    Finds memories relevant to the query using vector search combined with
    keyword matching and entity boosting.
    Provide at least one of user_id, agent_id, or run_id to scope the search.

    Args:
        query: Natural language search query.
        user_id: Restrict search to this user's memories.
        agent_id: Restrict search to this agent's memories.
        run_id: Restrict search to this session's memories.
        top_k: Maximum number of results to return (default 10).
        threshold: Minimum relevance score 0.0–1.0 (default 0.1). Increase to
                   filter out weak matches.
    """
    filters: dict = {}
    if user_id:
        filters["user_id"] = user_id
    if agent_id:
        filters["agent_id"] = agent_id
    if run_id:
        filters["run_id"] = run_id
    return await memory.search(query, filters=filters, top_k=top_k, threshold=threshold)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/mcp/test_server.py::test_add_memory tests/mcp/test_server.py::test_search_memories -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/mcp/server.py tests/mcp/test_server.py
git commit -m "feat: add add_memory and search_memories mcp tools"
```

---

### Task 4: Implement `get_memory` and `list_memories` tools

**Files:**
- Modify: `app/mcp/server.py`
- Modify: `tests/mcp/test_server.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/mcp/test_server.py`:

```python
@pytest.mark.asyncio
async def test_get_memory(mock_memory):
    mock_memory.get = AsyncMock(return_value={"id": "mem-1", "memory": "likes hiking"})
    with patch("app.mcp.server.memory", mock_memory):
        import app.mcp.server as srv
        result = await srv.get_memory(memory_id="mem-1")
    mock_memory.get.assert_called_once_with("mem-1")
    assert result == {"id": "mem-1", "memory": "likes hiking"}


@pytest.mark.asyncio
async def test_get_memory_not_found(mock_memory):
    mock_memory.get = AsyncMock(return_value=None)
    with patch("app.mcp.server.memory", mock_memory):
        import app.mcp.server as srv
        result = await srv.get_memory(memory_id="missing")
    assert result is None


@pytest.mark.asyncio
async def test_list_memories(mock_memory):
    mock_memory.get_all = AsyncMock(return_value={"results": [{"id": "mem-1", "memory": "likes hiking"}]})
    with patch("app.mcp.server.memory", mock_memory):
        import app.mcp.server as srv
        result = await srv.list_memories(user_id="user-123", top_k=5)
    mock_memory.get_all.assert_called_once_with(filters={"user_id": "user-123"}, top_k=5)
    assert result == {"results": [{"id": "mem-1", "memory": "likes hiking"}]}
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/mcp/test_server.py::test_get_memory tests/mcp/test_server.py::test_list_memories -v
```

Expected: FAIL — `AttributeError: module 'app.mcp.server' has no attribute 'get_memory'`

- [ ] **Step 3: Implement `get_memory` and `list_memories` in `server.py`**

Add to `server.py` after the existing tools:

```python
@mcp.tool()
async def get_memory(memory_id: str) -> dict | None:
    """Retrieve a single memory by its ID.

    Returns the memory object with its content and metadata, or None if not found.

    Args:
        memory_id: The unique identifier of the memory to retrieve.
    """
    return await memory.get(memory_id)


@mcp.tool()
async def list_memories(
    user_id: str | None = None,
    agent_id: str | None = None,
    run_id: str | None = None,
    top_k: int = 20,
) -> dict:
    """List all memories for a given scope.

    Returns all stored memories for the specified entity. Provide at least one
    of user_id, agent_id, or run_id to scope the results.

    Args:
        user_id: List memories belonging to this user.
        agent_id: List memories belonging to this agent.
        run_id: List memories belonging to this session.
        top_k: Maximum number of memories to return (default 20).
    """
    filters: dict = {}
    if user_id:
        filters["user_id"] = user_id
    if agent_id:
        filters["agent_id"] = agent_id
    if run_id:
        filters["run_id"] = run_id
    return await memory.get_all(filters=filters, top_k=top_k)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/mcp/test_server.py::test_get_memory tests/mcp/test_server.py::test_get_memory_not_found tests/mcp/test_server.py::test_list_memories -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/mcp/server.py tests/mcp/test_server.py
git commit -m "feat: add get_memory and list_memories mcp tools"
```

---

### Task 5: Implement `update_memory` and `delete_memory` tools

**Files:**
- Modify: `app/mcp/server.py`
- Modify: `tests/mcp/test_server.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/mcp/test_server.py`:

```python
@pytest.mark.asyncio
async def test_update_memory(mock_memory):
    mock_memory.update = AsyncMock(return_value={"message": "Memory updated successfully!"})
    with patch("app.mcp.server.memory", mock_memory):
        import app.mcp.server as srv
        result = await srv.update_memory(memory_id="mem-1", data="loves hiking")
    mock_memory.update.assert_called_once_with("mem-1", "loves hiking", None)
    assert result == {"message": "Memory updated successfully!"}


@pytest.mark.asyncio
async def test_delete_memory(mock_memory):
    mock_memory.delete = AsyncMock(return_value={"message": "Memory deleted successfully!"})
    with patch("app.mcp.server.memory", mock_memory):
        import app.mcp.server as srv
        result = await srv.delete_memory(memory_id="mem-1")
    mock_memory.delete.assert_called_once_with("mem-1")
    assert result == {"message": "Memory deleted successfully!"}
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/mcp/test_server.py::test_update_memory tests/mcp/test_server.py::test_delete_memory -v
```

Expected: FAIL — `AttributeError: module 'app.mcp.server' has no attribute 'update_memory'`

- [ ] **Step 3: Implement `update_memory` and `delete_memory` in `server.py`**

```python
@mcp.tool()
async def update_memory(
    memory_id: str,
    data: str,
    metadata: dict | None = None,
) -> dict:
    """Update the content of an existing memory.

    Replaces the stored text of a memory with new data.

    Args:
        memory_id: The unique identifier of the memory to update.
        data: The new text content for the memory.
        metadata: Optional key-value pairs to update on the memory.
    """
    return await memory.update(memory_id, data, metadata)


@mcp.tool()
async def delete_memory(memory_id: str) -> dict:
    """Delete a single memory by its ID.

    Permanently removes the memory from the vector store and history.

    Args:
        memory_id: The unique identifier of the memory to delete.
    """
    return await memory.delete(memory_id)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/mcp/test_server.py::test_update_memory tests/mcp/test_server.py::test_delete_memory -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/mcp/server.py tests/mcp/test_server.py
git commit -m "feat: add update_memory and delete_memory mcp tools"
```

---

### Task 6: Implement `delete_all_memories`, `get_memory_history`, and `reset_memory` tools

**Files:**
- Modify: `app/mcp/server.py`
- Modify: `tests/mcp/test_server.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/mcp/test_server.py`:

```python
@pytest.mark.asyncio
async def test_delete_all_memories(mock_memory):
    mock_memory.delete_all = AsyncMock(return_value={"message": "Memories deleted successfully!"})
    with patch("app.mcp.server.memory", mock_memory):
        import app.mcp.server as srv
        result = await srv.delete_all_memories(user_id="user-123")
    mock_memory.delete_all.assert_called_once_with(user_id="user-123", agent_id=None, run_id=None)
    assert result == {"message": "Memories deleted successfully!"}


@pytest.mark.asyncio
async def test_get_memory_history(mock_memory):
    mock_memory.history = AsyncMock(return_value=[{"event": "ADD", "data": "likes hiking"}])
    with patch("app.mcp.server.memory", mock_memory):
        import app.mcp.server as srv
        result = await srv.get_memory_history(memory_id="mem-1")
    mock_memory.history.assert_called_once_with("mem-1")
    assert result == {"results": [{"event": "ADD", "data": "likes hiking"}]}


@pytest.mark.asyncio
async def test_reset_memory(mock_memory):
    mock_memory.reset = AsyncMock(return_value=None)
    with patch("app.mcp.server.memory", mock_memory):
        import app.mcp.server as srv
        result = await srv.reset_memory()
    mock_memory.reset.assert_called_once()
    assert result == {"message": "All memories have been reset."}
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/mcp/test_server.py::test_delete_all_memories tests/mcp/test_server.py::test_get_memory_history tests/mcp/test_server.py::test_reset_memory -v
```

Expected: FAIL — `AttributeError: module 'app.mcp.server' has no attribute 'delete_all_memories'`

- [ ] **Step 3: Implement the three remaining tools in `server.py`**

```python
@mcp.tool()
async def delete_all_memories(
    user_id: str | None = None,
    agent_id: str | None = None,
    run_id: str | None = None,
) -> dict:
    """Delete all memories for a given scope.

    Permanently removes every memory belonging to the specified entity.
    Provide at least one of user_id, agent_id, or run_id.

    Args:
        user_id: Delete all memories for this user.
        agent_id: Delete all memories for this agent.
        run_id: Delete all memories for this session.
    """
    return await memory.delete_all(user_id=user_id, agent_id=agent_id, run_id=run_id)


@mcp.tool()
async def get_memory_history(memory_id: str) -> dict:
    """Get the change history of a memory.

    Returns all recorded events (ADD, UPDATE, DELETE) for a specific memory,
    ordered chronologically. Useful for auditing how a memory evolved.

    Args:
        memory_id: The unique identifier of the memory.
    """
    results = await memory.history(memory_id)
    return {"results": results}


@mcp.tool()
async def reset_memory() -> dict:
    """Reset the entire memory store.

    WARNING: This permanently deletes ALL memories across ALL users, agents,
    and sessions. This action cannot be undone. Use with extreme caution.
    """
    await memory.reset()
    return {"message": "All memories have been reset."}
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/mcp/test_server.py::test_delete_all_memories tests/mcp/test_server.py::test_get_memory_history tests/mcp/test_server.py::test_reset_memory -v
```

Expected: PASS

- [ ] **Step 5: Run the full MCP test suite**

```bash
uv run pytest tests/mcp/ -v
```

Expected: All tests PASS

- [ ] **Step 6: Commit**

```bash
git add app/mcp/server.py tests/mcp/test_server.py
git commit -m "feat: add delete_all_memories, get_memory_history, reset_memory mcp tools"
```

---

### Task 7: Smoke-test the running server

**Files:**
- No code changes — runtime verification only

- [ ] **Step 1: Start the MCP server**

In a terminal, run:

```bash
uv run python -m app.mcp.server
```

Expected output includes something like:
```
Starting MCP server 'folk-mem-zero' with SSE transport on http://0.0.0.0:8001/sse
```

- [ ] **Step 2: Verify the SSE endpoint responds**

In a second terminal:

```bash
curl -s http://localhost:8001/sse -H "Accept: text/event-stream" --max-time 3 || true
```

Expected: The connection opens (curl may timeout after 3s, that's fine — a 200 with `text/event-stream` content-type confirms the server is up).

- [ ] **Step 3: Verify tool list via MCP endpoint**

```bash
curl -s -X POST http://localhost:8001/messages \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}' | python3 -m json.tool
```

Expected: JSON response listing all 9 tools: `add_memory`, `search_memories`, `get_memory`, `list_memories`, `update_memory`, `delete_memory`, `delete_all_memories`, `get_memory_history`, `reset_memory`.

- [ ] **Step 4: Stop the server and commit nothing**

Press `Ctrl+C` to stop the server. No commit needed for this task.

---

### Task 8: Run full test suite and confirm no regressions

**Files:**
- No code changes

- [ ] **Step 1: Run all tests**

```bash
uv run pytest tests/ -v
```

Expected: All existing tests and new MCP tests PASS.

- [ ] **Step 2: Run linter**

```bash
uv run ruff check app/mcp/ tests/mcp/
```

Expected: No issues reported.

- [ ] **Step 3: Run formatter check**

```bash
uv run ruff format --check app/mcp/ tests/mcp/
```

Expected: No issues (or apply `uv run ruff format app/mcp/ tests/mcp/` if needed and commit the formatting fix).

- [ ] **Step 4: Final commit if formatting was applied**

If `ruff format` made changes:

```bash
git add app/mcp/ tests/mcp/
git commit -m "chore: apply ruff formatting to mcp module"
```
