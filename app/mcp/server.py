from fastmcp import FastMCP

from app.config import get_settings
from app.dependencies import create_memory

settings = get_settings()
memory = create_memory(settings)

mcp = FastMCP("folk-mem-zero")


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


if __name__ == "__main__":
    mcp.run(transport="sse", host="0.0.0.0", port=settings.mcp_port)
