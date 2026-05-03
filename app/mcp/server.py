from fastmcp import FastMCP

from app.config import get_settings
from app.dependencies import create_memory

mcp = FastMCP("folk-mem-zero")
memory = None  # Initialized at startup via _init()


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
        threshold: Minimum relevance score 0.0-1.0 (default 0.1). Increase to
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


if __name__ == "__main__":
    settings = get_settings()
    memory = create_memory(settings)
    mcp.run(transport="sse", host="0.0.0.0", port=settings.mcp_port)
