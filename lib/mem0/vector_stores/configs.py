from typing import Any, Optional

from pydantic import BaseModel, Field


class VectorStoreConfig(BaseModel):
    provider: str = Field(default="qdrant", description="Provider of the vector store")
    config: Optional[Any] = Field(default=None, description="Provider-specific config object or dict")
