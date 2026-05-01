# FastAPI Memory Service Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a FastAPI service in `app/` that exposes 9 CRUD endpoints over `AsyncMemory`.

**Architecture:** The app lives in `app/api/main.py` with all memory routes in `app/api/routers/memories.py`. A single `AsyncMemory` instance is created at startup via lifespan, stored in `app.state.memory`, and injected into routes via `Depends(get_memory)`. LangChain objects (ChatOpenAI, OpenAIEmbeddings, AmazonS3Vectors) are wired directly into `AsyncMemory.__init__`, bypassing the factory system.

**Tech Stack:** FastAPI, uvicorn, pydantic-settings, langchain-openai, langchain-aws (AmazonS3Vectors), httpx + pytest-asyncio for testing.

---

## File Map

| File | Action | Responsibility |
|------|--------|----------------|
| `pyproject.toml` | Modify | Add fastapi, uvicorn, httpx, pytest-asyncio deps; add pytest pythonpath |
| `lib/mem0/vector_stores/configs.py` | Create | `VectorStoreConfig` Pydantic model (missing from local fork) |
| `app/__init__.py` | Create | Package marker |
| `app/config.py` | Create | pydantic-settings `Settings`; `get_settings()` cached |
| `app/schemas.py` | Create | Request/response Pydantic models |
| `app/dependencies.py` | Create | `create_memory(settings)` factory + `get_memory(request)` FastAPI dependency |
| `app/api/__init__.py` | Create | Package marker |
| `app/api/main.py` | Create | FastAPI app + lifespan + router registration |
| `app/api/routers/__init__.py` | Create | Package marker |
| `app/api/routers/memories.py` | Create | All 9 memory endpoints |
| `tests/__init__.py` | Create | Package marker |
| `tests/api/__init__.py` | Create | Package marker |
| `tests/api/conftest.py` | Create | Shared `mock_memory` and `client` fixtures |
| `tests/api/test_memories.py` | Create | All endpoint tests |

---

## Task 1: Add dependencies and fix pytest path

**Files:**
- Modify: `pyproject.toml`

- [ ] **Step 1: Add runtime and test dependencies + pytest pythonpath**

Open `pyproject.toml` and replace the `dependencies` list and add pytest config:

```toml
[project]
name = "folk-mem-zero"
version = "0.1.0"
description = "Add your description here"
readme = "README.md"
requires-python = ">=3.12"
dependencies = [
    "boto3>=1.43.1",
    "fastapi>=0.115.0",
    "langchain>=1.2.17",
    "langchain-aws>=1.4.5",
    "langchain-community>=0.4.1",
    "langchain-openai>=1.2.1",
    "pydantic",
    "pydantic-settings>=2.0.0",
    "sqlalchemy>=2.0.49",
    "uvicorn[standard]>=0.30.0",
]

[tool.hatch.build.targets.wheel]
packages = ["lib/mem0"]

[dependency-groups]
dev = [
    "httpx>=0.27.0",
    "pytest>=8.0.0",
    "pytest-asyncio>=0.23.0",
    "ruff>=0.15.12",
]

[tool.pytest.ini_options]
asyncio_mode = "auto"
pythonpath = [".", "lib"]
```

- [ ] **Step 2: Sync dependencies**

```bash
uv sync
```

Expected: resolves and installs fastapi, uvicorn, httpx, pytest-asyncio.

---

## Task 2: Create VectorStoreConfig (missing from local fork)

The local `mem0` fork is missing `lib/mem0/vector_stores/configs.py`, which `mem0.configs.base.MemoryConfig` imports. Without it, any import of `MemoryConfig` fails.

**Files:**
- Create: `lib/mem0/vector_stores/configs.py`

- [ ] **Step 1: Write the failing test**

Create `tests/__init__.py` and `tests/api/__init__.py` as empty files, then:

```python
# tests/test_vector_store_config.py
from mem0.vector_stores.configs import VectorStoreConfig


def test_vector_store_config_defaults():
    cfg = VectorStoreConfig()
    assert cfg.provider == "qdrant"
    assert cfg.config is None


def test_vector_store_config_langchain():
    cfg = VectorStoreConfig(provider="langchain", config={"collection_name": "test"})
    assert cfg.provider == "langchain"
    assert cfg.config == {"collection_name": "test"}
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_vector_store_config.py -v
```

Expected: `ModuleNotFoundError: No module named 'mem0.vector_stores.configs'`

- [ ] **Step 3: Create the missing module**

```python
# lib/mem0/vector_stores/configs.py
from typing import Any, Optional

from pydantic import BaseModel, Field


class VectorStoreConfig(BaseModel):
    provider: str = Field(default="qdrant", description="Provider of the vector store")
    config: Optional[Any] = Field(default=None, description="Provider-specific config object or dict")
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/test_vector_store_config.py -v
```

Expected: 2 PASSED.

- [ ] **Step 5: Commit**

```bash
git add lib/mem0/vector_stores/configs.py tests/__init__.py tests/api/__init__.py tests/test_vector_store_config.py
git commit -m "fix: add missing VectorStoreConfig to vector_stores module"
```

---

## Task 3: Configuration module

**Files:**
- Create: `app/__init__.py`
- Create: `app/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Create package markers**

Create empty `app/__init__.py`.

- [ ] **Step 2: Write the failing test**

```python
# tests/test_config.py
import pytest
from app.config import get_settings


def test_settings_reads_required_env_vars(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("S3_VECTOR_BUCKET_NAME", "my-bucket")
    monkeypatch.setenv("S3_VECTOR_INDEX_NAME", "my-index")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIATEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret123")

    get_settings.cache_clear()
    settings = get_settings()

    assert settings.openai_api_key == "sk-test-key"
    assert settings.s3_vector_bucket_name == "my-bucket"
    assert settings.s3_vector_index_name == "my-index"


def test_settings_has_defaults(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("S3_VECTOR_BUCKET_NAME", "my-bucket")
    monkeypatch.setenv("S3_VECTOR_INDEX_NAME", "my-index")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIATEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret123")

    get_settings.cache_clear()
    settings = get_settings()

    assert settings.openai_embedding_model == "text-embedding-3-small"
    assert settings.openai_llm_model == "gpt-4o"
    assert settings.aws_region == "us-east-1"
```

- [ ] **Step 3: Run test to verify it fails**

```bash
uv run pytest tests/test_config.py -v
```

Expected: `ModuleNotFoundError: No module named 'app'`

- [ ] **Step 4: Implement config module**

```python
# app/config.py
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openai_api_key: str
    openai_embedding_model: str = "text-embedding-3-small"
    openai_llm_model: str = "gpt-4o"
    s3_vector_bucket_name: str
    s3_vector_index_name: str
    aws_access_key_id: str
    aws_secret_access_key: str
    aws_region: str = "us-east-1"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

- [ ] **Step 5: Run test to verify it passes**

```bash
uv run pytest tests/test_config.py -v
```

Expected: 2 PASSED.

- [ ] **Step 6: Commit**

```bash
git add app/__init__.py app/config.py tests/test_config.py
git commit -m "feat: add app config module with pydantic-settings"
```

---

## Task 4: Schemas

No separate test needed — schemas are exercised by all endpoint tests.

**Files:**
- Create: `app/schemas.py`

- [ ] **Step 1: Write schemas**

```python
# app/schemas.py
from pydantic import BaseModel


class EntityScope(BaseModel):
    user_id: str | None = None
    agent_id: str | None = None
    run_id: str | None = None


class AddMemoryRequest(EntityScope):
    messages: str | list[dict]
    metadata: dict | None = None
    infer: bool = True


class ListMemoriesRequest(EntityScope):
    top_k: int = 20


class SearchMemoriesRequest(EntityScope):
    query: str
    top_k: int = 20
    threshold: float = 0.1
    filters: dict | None = None


class UpdateMemoryRequest(BaseModel):
    data: str
    metadata: dict | None = None
```

- [ ] **Step 2: Commit**

```bash
git add app/schemas.py
git commit -m "feat: add API request/response schemas"
```

---

## Task 5: App skeleton and dependencies

**Files:**
- Create: `app/dependencies.py`
- Create: `app/api/__init__.py`
- Create: `app/api/main.py`
- Create: `app/api/routers/__init__.py`

- [ ] **Step 1: Create package markers**

Create empty `app/api/__init__.py` and `app/api/routers/__init__.py`.

- [ ] **Step 2: Implement dependencies module**

```python
# app/dependencies.py
from fastapi import Request

from langchain_aws.vectorstores import AmazonS3Vectors
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from mem0.configs.base import MemoryConfig
from mem0.configs.embeddings.base import BaseEmbedderConfig
from mem0.configs.llms.base import BaseLlmConfig
from mem0.configs.vector_stores.langchain import LangchainConfig
from mem0.embeddings.langchain import LangchainEmbedding
from mem0.llms.langchain import LangchainLLM
from mem0.memory.main import AsyncMemory
from mem0.vector_stores.configs import VectorStoreConfig
from mem0.vector_stores.langchain import LangchainVectorStore

from app.config import Settings


def create_memory(settings: Settings) -> AsyncMemory:
    openai_llm = ChatOpenAI(model=settings.openai_llm_model, api_key=settings.openai_api_key)
    openai_embedder = OpenAIEmbeddings(model=settings.openai_embedding_model, api_key=settings.openai_api_key)
    s3_vs = AmazonS3Vectors(
        vector_bucket_name=settings.s3_vector_bucket_name,
        index_name=settings.s3_vector_index_name,
        embedding=openai_embedder,
        aws_access_key_id=settings.aws_access_key_id,
        aws_secret_access_key=settings.aws_secret_access_key,
        region_name=settings.aws_region,
    )

    langchain_vs = LangchainVectorStore(client=s3_vs)
    langchain_llm = LangchainLLM(config=BaseLlmConfig(model=openai_llm))
    langchain_embedder = LangchainEmbedding(config=BaseEmbedderConfig(model=openai_embedder))

    config = MemoryConfig(
        vector_store=VectorStoreConfig(
            provider="langchain",
            config=LangchainConfig(client=s3_vs),
        )
    )

    return AsyncMemory(
        embedding_model=langchain_embedder,
        vector_store=langchain_vs,
        llm=langchain_llm,
        config=config,
    )


def get_memory(request: Request) -> AsyncMemory:
    return request.app.state.memory
```

- [ ] **Step 3: Implement app main**

```python
# app/api/main.py
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routers.memories import router as memories_router
from app.config import get_settings
from app.dependencies import create_memory


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.memory = create_memory(settings)
    yield
    app.state.memory.close()


app = FastAPI(lifespan=lifespan)
app.include_router(memories_router)
```

- [ ] **Step 4: Create empty router placeholder**

```python
# app/api/routers/memories.py
from fastapi import APIRouter

router = APIRouter(prefix="/memories", tags=["memories"])
```

- [ ] **Step 5: Verify imports are clean**

```bash
uv run python -c "from app.api.main import app; print('ok')"
```

Expected: ok (imports succeed without touching S3/OpenAI).

- [ ] **Step 6: Commit**

```bash
git add app/dependencies.py app/api/__init__.py app/api/main.py app/api/routers/__init__.py app/api/routers/memories.py
git commit -m "feat: add app skeleton with FastAPI lifespan and dependency wiring"
```

---

## Task 6: Test fixture and POST /memories

**Files:**
- Create: `tests/api/conftest.py`
- Modify: `app/api/routers/memories.py`
- Create: `tests/api/test_memories.py`

- [ ] **Step 1: Create shared test fixtures**

```python
# tests/api/conftest.py
import pytest
from httpx import ASGITransport, AsyncClient
from unittest.mock import AsyncMock, MagicMock

from app.api.main import app
from app.dependencies import get_memory


@pytest.fixture
def mock_memory():
    m = MagicMock()
    m.add = AsyncMock(return_value={"results": [{"id": "mem-1", "memory": "likes hiking"}]})
    m.get = AsyncMock(return_value={"id": "mem-1", "memory": "likes hiking", "created_at": "2026-01-01T00:00:00Z"})
    m.get_all = AsyncMock(return_value={"results": [{"id": "mem-1", "memory": "likes hiking"}]})
    m.search = AsyncMock(return_value={"results": [{"id": "mem-1", "memory": "likes hiking", "score": 0.95}]})
    m.update = AsyncMock(return_value={"message": "Memory updated successfully!"})
    m.delete = AsyncMock(return_value={"message": "Memory deleted successfully!"})
    m.delete_all = AsyncMock(return_value={"message": "Memories deleted successfully!"})
    m.reset = AsyncMock(return_value=None)
    m.history = AsyncMock(return_value=[{"event": "ADD", "data": "likes hiking", "timestamp": "2026-01-01T00:00:00Z"}])
    return m


@pytest.fixture
async def client(mock_memory):
    app.dependency_overrides[get_memory] = lambda: mock_memory
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()
```

- [ ] **Step 2: Write the failing test for POST /memories**

```python
# tests/api/test_memories.py
import pytest


async def test_add_memory(client, mock_memory):
    response = await client.post("/memories", json={
        "messages": "I like hiking on weekends",
        "user_id": "user-1",
    })
    assert response.status_code == 200
    body = response.json()
    assert "results" in body
    mock_memory.add.assert_called_once_with(
        "I like hiking on weekends",
        user_id="user-1",
        agent_id=None,
        run_id=None,
        metadata=None,
        infer=True,
    )


async def test_add_memory_with_messages_list(client, mock_memory):
    response = await client.post("/memories", json={
        "messages": [{"role": "user", "content": "I prefer tea over coffee"}],
        "agent_id": "agent-1",
        "metadata": {"source": "chat"},
    })
    assert response.status_code == 200
    mock_memory.add.assert_called_once()
    call_kwargs = mock_memory.add.call_args
    assert call_kwargs.kwargs["agent_id"] == "agent-1"
    assert call_kwargs.kwargs["metadata"] == {"source": "chat"}
```

- [ ] **Step 3: Run test to verify it fails**

```bash
uv run pytest tests/api/test_memories.py::test_add_memory -v
```

Expected: FAILED — 404 Not Found (route not yet defined).

- [ ] **Step 4: Implement POST /memories**

Replace `app/api/routers/memories.py` with:

```python
# app/api/routers/memories.py
from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_memory
from app.schemas import AddMemoryRequest, EntityScope, ListMemoriesRequest, SearchMemoriesRequest, UpdateMemoryRequest

router = APIRouter(prefix="/memories", tags=["memories"])


def _scope_to_filters(scope: EntityScope, extra: dict | None = None) -> dict:
    filters = {}
    if scope.user_id:
        filters["user_id"] = scope.user_id
    if scope.agent_id:
        filters["agent_id"] = scope.agent_id
    if scope.run_id:
        filters["run_id"] = scope.run_id
    if extra:
        filters.update(extra)
    return filters


@router.post("/search")
async def search_memories(body: SearchMemoriesRequest, memory=Depends(get_memory)):
    filters = _scope_to_filters(body, body.filters)
    return await memory.search(body.query, filters=filters, top_k=body.top_k, threshold=body.threshold)


@router.post("/reset")
async def reset_memories(memory=Depends(get_memory)):
    await memory.reset()
    return {"message": "Memory reset successfully!"}


@router.post("")
async def add_memory(body: AddMemoryRequest, memory=Depends(get_memory)):
    return await memory.add(
        body.messages,
        user_id=body.user_id,
        agent_id=body.agent_id,
        run_id=body.run_id,
        metadata=body.metadata,
        infer=body.infer,
    )


@router.get("/{memory_id}/history")
async def get_memory_history(memory_id: str, memory=Depends(get_memory)):
    history = await memory.history(memory_id)
    return {"results": history}


@router.get("/{memory_id}")
async def get_memory_by_id(memory_id: str, memory=Depends(get_memory)):
    result = await memory.get(memory_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Memory {memory_id} not found")
    return result


@router.get("")
async def list_memories(
    user_id: str | None = None,
    agent_id: str | None = None,
    run_id: str | None = None,
    top_k: int = 20,
    memory=Depends(get_memory),
):
    filters = _scope_to_filters(EntityScope(user_id=user_id, agent_id=agent_id, run_id=run_id))
    return await memory.get_all(filters=filters, top_k=top_k)


@router.patch("/{memory_id}")
async def update_memory(memory_id: str, body: UpdateMemoryRequest, memory=Depends(get_memory)):
    return await memory.update(memory_id, body.data, body.metadata)


@router.delete("/{memory_id}")
async def delete_memory(memory_id: str, memory=Depends(get_memory)):
    return await memory.delete(memory_id)


@router.delete("")
async def delete_all_memories(body: EntityScope, memory=Depends(get_memory)):
    return await memory.delete_all(
        user_id=body.user_id,
        agent_id=body.agent_id,
        run_id=body.run_id,
    )
```

- [ ] **Step 5: Run add tests to verify they pass**

```bash
uv run pytest tests/api/test_memories.py::test_add_memory tests/api/test_memories.py::test_add_memory_with_messages_list -v
```

Expected: 2 PASSED.

---

## Task 7: GET /memories/{id} and GET /memories

**Files:**
- Modify: `tests/api/test_memories.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/api/test_memories.py`:

```python
async def test_get_memory(client, mock_memory):
    response = await client.get("/memories/mem-1")
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == "mem-1"
    mock_memory.get.assert_called_once_with("mem-1")


async def test_get_memory_not_found(client, mock_memory):
    mock_memory.get.return_value = None
    response = await client.get("/memories/nonexistent")
    assert response.status_code == 404
    assert "nonexistent" in response.json()["detail"]


async def test_list_memories(client, mock_memory):
    response = await client.get("/memories", params={"user_id": "user-1", "top_k": 5})
    assert response.status_code == 200
    body = response.json()
    assert "results" in body
    mock_memory.get_all.assert_called_once_with(filters={"user_id": "user-1"}, top_k=5)
```

- [ ] **Step 2: Run tests to verify they pass**

```bash
uv run pytest tests/api/test_memories.py::test_get_memory tests/api/test_memories.py::test_get_memory_not_found tests/api/test_memories.py::test_list_memories -v
```

Expected: 3 PASSED (routes already defined in Task 6).

---

## Task 8: POST /memories/search

**Files:**
- Modify: `tests/api/test_memories.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/api/test_memories.py`:

```python
async def test_search_memories(client, mock_memory):
    response = await client.post("/memories/search", json={
        "query": "outdoor activities",
        "user_id": "user-1",
        "top_k": 3,
        "threshold": 0.5,
    })
    assert response.status_code == 200
    body = response.json()
    assert "results" in body
    mock_memory.search.assert_called_once_with(
        "outdoor activities",
        filters={"user_id": "user-1"},
        top_k=3,
        threshold=0.5,
    )


async def test_search_memories_with_extra_filters(client, mock_memory):
    response = await client.post("/memories/search", json={
        "query": "outdoor activities",
        "user_id": "user-1",
        "filters": {"category": "hobby"},
    })
    assert response.status_code == 200
    call_kwargs = mock_memory.search.call_args.kwargs
    assert call_kwargs["filters"] == {"user_id": "user-1", "category": "hobby"}
```

- [ ] **Step 2: Run tests to verify they pass**

```bash
uv run pytest tests/api/test_memories.py::test_search_memories tests/api/test_memories.py::test_search_memories_with_extra_filters -v
```

Expected: 2 PASSED.

---

## Task 9: GET /memories/{id}/history

**Files:**
- Modify: `tests/api/test_memories.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/api/test_memories.py`:

```python
async def test_get_memory_history(client, mock_memory):
    response = await client.get("/memories/mem-1/history")
    assert response.status_code == 200
    body = response.json()
    assert "results" in body
    assert len(body["results"]) == 1
    assert body["results"][0]["event"] == "ADD"
    mock_memory.history.assert_called_once_with("mem-1")
```

- [ ] **Step 2: Run test to verify it passes**

```bash
uv run pytest tests/api/test_memories.py::test_get_memory_history -v
```

Expected: 1 PASSED.

---

## Task 10: PATCH /memories/{id} and DELETE /memories/{id}

**Files:**
- Modify: `tests/api/test_memories.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/api/test_memories.py`:

```python
async def test_update_memory(client, mock_memory):
    response = await client.patch("/memories/mem-1", json={
        "data": "likes hiking and camping",
        "metadata": {"updated_by": "user"},
    })
    assert response.status_code == 200
    assert response.json()["message"] == "Memory updated successfully!"
    mock_memory.update.assert_called_once_with(
        "mem-1",
        "likes hiking and camping",
        {"updated_by": "user"},
    )


async def test_delete_memory(client, mock_memory):
    response = await client.delete("/memories/mem-1")
    assert response.status_code == 200
    assert response.json()["message"] == "Memory deleted successfully!"
    mock_memory.delete.assert_called_once_with("mem-1")
```

- [ ] **Step 2: Run tests to verify they pass**

```bash
uv run pytest tests/api/test_memories.py::test_update_memory tests/api/test_memories.py::test_delete_memory -v
```

Expected: 2 PASSED.

---

## Task 11: DELETE /memories and POST /memories/reset

**Files:**
- Modify: `tests/api/test_memories.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/api/test_memories.py`:

```python
async def test_delete_all_memories(client, mock_memory):
    response = await client.request(
        "DELETE",
        "/memories",
        json={"user_id": "user-1"},
    )
    assert response.status_code == 200
    assert response.json()["message"] == "Memories deleted successfully!"
    mock_memory.delete_all.assert_called_once_with(
        user_id="user-1",
        agent_id=None,
        run_id=None,
    )


async def test_reset_memories(client, mock_memory):
    response = await client.post("/memories/reset")
    assert response.status_code == 200
    assert response.json()["message"] == "Memory reset successfully!"
    mock_memory.reset.assert_called_once()
```

- [ ] **Step 2: Run tests to verify they pass**

```bash
uv run pytest tests/api/test_memories.py::test_delete_all_memories tests/api/test_memories.py::test_reset_memories -v
```

Expected: 2 PASSED.

---

## Task 12: Full test suite and final commit

- [ ] **Step 1: Run full test suite**

```bash
uv run pytest tests/ -v
```

Expected: all tests PASSED, no failures.

- [ ] **Step 2: Verify app starts cleanly (import check)**

```bash
uv run python -c "from app.api.main import app; print(f'Routes: {[r.path for r in app.routes]}')"
```

Expected output includes all 9 `/memories*` paths.

- [ ] **Step 3: Commit everything**

```bash
git add app/ tests/ lib/mem0/vector_stores/configs.py pyproject.toml
git commit -m "feat: add FastAPI memory service with full CRUD API"
```
