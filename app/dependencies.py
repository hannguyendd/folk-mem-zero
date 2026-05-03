from fastapi import Request

from langchain_postgres import PGVector
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from mem0.configs.base import MemoryConfig
from mem0.configs.embeddings.base import BaseEmbedderConfig
from mem0.configs.llms.base import BaseLlmConfig
from mem0.configs.vector_stores.langchain import LangchainConfig
from mem0.embeddings.langchain import LangchainEmbedding
from mem0.llms.langchain import LangchainLLM
from mem0.memory.main import AsyncMemory
from mem0.vector_stores.configs import VectorStoreConfig
from mem0.vector_stores.langchain import LangchainVectorStore

from app.config import Settings


def create_memory(settings: Settings) -> AsyncMemory:
    openai_llm = ChatOpenAI(
        model=settings.openai_llm_model, api_key=settings.openai_api_key, base_url=settings.openai_base_url
    )
    openai_embedder = OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        check_embedding_ctx_length=False,
    )
    # s3_vs = AmazonS3Vectors(
    #     vector_bucket_name=settings.s3_vector_bucket_name,
    #     index_name=settings.s3_vector_index_name,
    #     embedding=openai_embedder,
    #     aws_access_key_id=settings.aws_access_key_id,
    #     aws_secret_access_key=settings.aws_secret_access_key,
    #     region_name=settings.aws_region,
    # )

    pgvector_vs = PGVector(
        embeddings=openai_embedder,
        collection_name=settings.pgvector_collection_name,
        connection=settings.pgvector_connection,
    )

    langchain_vs = LangchainVectorStore(client=pgvector_vs)
    langchain_llm = LangchainLLM(config=BaseLlmConfig(model=openai_llm))
    langchain_embedder = LangchainEmbedding(config=BaseEmbedderConfig(model=openai_embedder))

    config = MemoryConfig(
        vector_store=VectorStoreConfig(
            provider="langchain",
            config=LangchainConfig(client=pgvector_vs),
        ),
        history_db_path=settings.history_db_path,
    )

    return AsyncMemory(
        embedding_model=langchain_embedder,
        vector_store=langchain_vs,
        llm=langchain_llm,
        config=config,
    )


def get_memory(request: Request) -> AsyncMemory:
    return request.app.state.memory
