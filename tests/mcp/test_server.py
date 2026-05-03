from unittest.mock import AsyncMock, patch
import pytest


def test_mcp_module_imports():
    import app.mcp.server as srv
    assert hasattr(srv, "mcp")
    assert hasattr(srv, "memory")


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
