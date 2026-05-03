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
