from app.config import get_settings


def test_settings_reads_required_env_vars(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("S3_VECTOR_BUCKET_NAME", "my-bucket")
    monkeypatch.setenv("S3_VECTOR_INDEX_NAME", "my-index")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIATEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret123")

    get_settings.cache_clear()
    settings = get_settings()

    assert settings.openai_api_key == "sk-test-key"
    assert settings.s3_vector_bucket_name == "my-bucket"
    assert settings.s3_vector_index_name == "my-index"


def test_settings_has_defaults(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("S3_VECTOR_BUCKET_NAME", "my-bucket")
    monkeypatch.setenv("S3_VECTOR_INDEX_NAME", "my-index")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIATEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret123")

    get_settings.cache_clear()
    settings = get_settings()

    assert settings.openai_embedding_model == "text-embedding-3-small"
    assert settings.openai_llm_model == "gpt-4o"
    assert settings.aws_region == "us-east-1"
