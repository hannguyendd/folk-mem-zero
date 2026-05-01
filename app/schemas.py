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
