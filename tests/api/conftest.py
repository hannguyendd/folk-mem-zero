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
