from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_memory
from app.schemas import AddMemoryRequest, EntityScope, SearchMemoriesRequest, UpdateMemoryRequest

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
