# FastAPI Memory Service Design

**Date:** 2026-05-01  
**Status:** Approved

## Overview

A FastAPI service in `app/` that exposes CRUD operations over the `AsyncMemory` engine in `lib/mem0/`. No authentication (internal service). Configuration via `pydantic-settings`.

## Project Structure

```
app/
  config.py        # pydantic-settings Settings
  dependencies.py  # AsyncMemory singleton (injected via Depends)
  schemas.py       # Pydantic request/response models
  api/
    main.py        # FastAPI app + lifespan
    routers/
      __init__.py
      memories.py  # all memory endpoints
```

## Configuration (`app/config.py`)

`pydantic-settings` `Settings` class, reads from environment variables (and `.env` file):

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | OpenAI API key |
| `OPENAI_EMBEDDING_MODEL` | e.g. `text-embedding-3-small` |
| `OPENAI_LLM_MODEL` | e.g. `gpt-4o` |
| `S3_VECTOR_BUCKET_NAME` | S3 vector bucket name |
| `S3_VECTOR_INDEX_NAME` | S3 vector index name |
| `AWS_ACCESS_KEY_ID` | AWS access key |
| `AWS_SECRET_ACCESS_KEY` | AWS secret key |
| `AWS_REGION` | AWS region |

A `get_settings()` function cached with `@lru_cache` ensures env vars are read once at startup.

## Dependencies (`app/dependencies.py`)

A single `AsyncMemory` instance is created during the FastAPI `lifespan` in `app/api/main.py` and stored in `app.state.memory`. Exposed via a `get_memory()` dependency function used with `Depends`.

LangChain objects are wired into `MemoryConfig`:

```python
llm      = ChatOpenAI(model=settings.openai_llm_model, api_key=settings.openai_api_key)
embedder = OpenAIEmbeddings(model=settings.openai_embedding_model, api_key=settings.openai_api_key)
vs       = AmazonS3Vectors(
               vector_bucket_name=settings.s3_vector_bucket_name,
               index_name=settings.s3_vector_index_name,
               embedding=embedder,
               aws_access_key_id=settings.aws_access_key_id,
               aws_secret_access_key=settings.aws_secret_access_key,
               region_name=settings.aws_region,
           )

memory = AsyncMemory(config=MemoryConfig(
    llm=LlmConfig(provider="langchain", config={"model": llm}),
    embedder=EmbedderConfig(provider="langchain", config={"model": embedder}),
    vector_store=VectorStoreConfig(provider="langchain", config={"client": vs}),
))
```

`memory.close()` is called on shutdown.

## Schemas (`app/schemas.py`)

```python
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

class MemoryResponse(BaseModel):
    results: list[dict]
```

## API Routes (`app/api/routers/memories.py`)

Router prefix: `/memories`

| Method | Path | AsyncMemory call | Description |
|--------|------|------------------|-------------|
| `POST` | `/memories` | `add(messages, user_id=..., agent_id=..., run_id=..., metadata=..., infer=...)` | Create memories from messages |
| `GET` | `/memories/{memory_id}` | `get(memory_id)` | Get a single memory by ID |
| `GET` | `/memories` | `get_all(filters={user_id, agent_id, run_id}, top_k=...)` | List memories by scope |
| `POST` | `/memories/search` | `search(query, filters={...}, top_k=..., threshold=...)` | Semantic + keyword search |
| `PATCH` | `/memories/{memory_id}` | `update(memory_id, data, metadata)` | Update memory content |
| `DELETE` | `/memories/{memory_id}` | `delete(memory_id)` | Delete a single memory |
| `DELETE` | `/memories` | `delete_all(user_id=..., agent_id=..., run_id=...)` | Delete all memories for a scope (at least one filter required) |
| `POST` | `/memories/reset` | `reset()` | Wipe the entire memory store |
| `GET` | `/memories/{memory_id}/history` | `history(memory_id)` | Get change history for a memory |

**Path ordering note:** `/memories/search` and `/memories/reset` must be registered before `/memories/{memory_id}` to avoid the literal segments being captured as IDs.

## Error Handling

- `404` when `get()` returns `None`
- `422` FastAPI default for validation errors
- `500` for unexpected `AsyncMemory` exceptions, logged server-side

## Dependencies to Add

- `fastapi`
- `uvicorn`
- `pydantic-settings`
