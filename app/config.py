import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

_DEFAULT_HISTORY_DB_PATH = os.path.join(os.path.expanduser("~"), ".mem0", "history.db")


class Settings(BaseSettings):
    # OpenAI configuration
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str
    openai_embedding_model: str = "text-embedding-3-small"
    openai_llm_model: str = "gpt-4o"

    # PostgreSQL configuration
    pgvector_connection: str = "postgresql+psycopg://postgres:password@localhost:5432/vectordb"
    pgvector_collection_name: str = "mem0_local"

    # SQLite configuration
    history_db_path: str = _DEFAULT_HISTORY_DB_PATH

    # MCP server configuration
    mcp_port: int = 8001

    # Amazon S3 configuration
    s3_vector_bucket_name: str | None = None
    s3_vector_index_name: str | None = None
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_region: str = "us-east-1"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
