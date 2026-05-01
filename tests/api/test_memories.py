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


async def test_get_memory_history(client, mock_memory):
    response = await client.get("/memories/mem-1/history")
    assert response.status_code == 200
    body = response.json()
    assert "results" in body
    assert len(body["results"]) == 1
    assert body["results"][0]["event"] == "ADD"
    mock_memory.history.assert_called_once_with("mem-1")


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
