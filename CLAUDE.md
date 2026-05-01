# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`folk-mem-zero` is a fork/customization of the [mem0](https://github.com/mem0ai/mem0) memory library. The local `lib/mem0/` package shadows the upstream package and is the primary area of development. The entry point is `main.py`.

Python 3.12, managed with `uv` and `pyproject.toml`.

## Commands

```bash
# Install dependencies
uv sync

# Run the project
uv run python main.py

# Run tests
uv run pytest tests/

# Run a single test
uv run pytest tests/path/to/test.py::test_name

# Lint
uv run ruff check

# Format
uv run ruff format
```

Ruff line-length is 120. Exclude paths: `embedchain/`, `openmemory/`.

## Architecture

### Core memory layer (`lib/mem0/memory/`)

`AsyncMemory` (`lib/mem0/memory/main.py`) is the primary class — all CRUD operations are async-first. A `Memory` sync wrapper may exist in `orginal_main.py` (note: typo in filename is intentional, it's the old upstream code preserved for reference).

Every operation requires at least one of `user_id`, `agent_id`, or `run_id` to scope memories. These are passed as keyword arguments to `add`, `search`, `get_all`, etc.

`SQLiteManager` (`lib/mem0/memory/storage.py`) stores operation history in `~/.mem0/history.db`.

### Search pipeline (3-layer scoring)

`_search_vector_store` combines:
1. Semantic search (vector cosine similarity)
2. BM25 keyword search on lemmatized text (`lib/mem0/utils/lemmatization.py`)
3. Entity-boost: named entities extracted from query are looked up in a separate entity collection (`{collection_name}_entities`), boosting scores of linked memories

Scoring is in `lib/mem0/utils/scoring.py`.

### Configuration (`lib/mem0/configs/`)

`MemoryConfig` (Pydantic) composes `LlmConfig`, `EmbedderConfig`, `VectorStoreConfig`, and optional `RerankerConfig`. Config flows through factory classes.

### Factories (`lib/mem0/utils/factory.py`)

`LlmFactory`, `EmbedderFactory`, `VectorStoreFactory`, and `RerankerFactory` map provider name strings to class paths and instantiate via `importlib`. This allows adding new providers without modifying the core memory logic.

Supported LLM providers include: `openai`, `anthropic`, `aws_bedrock`, `azure_openai`, `langchain`, `gemini`, `ollama`, and more.

Supported vector stores include: `qdrant`, `chroma`, `pgvector`, `opensearch`, `pinecone`, `mongodb`, `langchain`, and more.

### LangChain integration (`lib/mem0/llms/langchain.py`, `lib/mem0/vector_stores/langchain.py`, `lib/mem0/embeddings/langchain.py`)

Custom wrappers that adapt LangChain `BaseChatModel` / `VectorStore` / `Embeddings` objects into the mem0 base interfaces. This is the primary integration path used in this fork (dependencies include `langchain-aws` and `langchain-openai`).
