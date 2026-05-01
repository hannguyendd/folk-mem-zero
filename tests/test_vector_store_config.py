from mem0.vector_stores.configs import VectorStoreConfig


def test_vector_store_config_defaults():
    cfg = VectorStoreConfig()
    assert cfg.provider == "qdrant"
    assert cfg.config is None


def test_vector_store_config_langchain():
    cfg = VectorStoreConfig(provider="langchain", config={"collection_name": "test"})
    assert cfg.provider == "langchain"
    assert cfg.config == {"collection_name": "test"}
