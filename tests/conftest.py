import os

import pytest

# Default test values matching .env.example, applied before any test runs.
# This ensures shell env vars don't override pydantic-settings defaults in tests.
_TEST_ENV_DEFAULTS = {
    "OPENAI_EMBEDDING_MODEL": "text-embedding-3-small",
    "OPENAI_LLM_MODEL": "gpt-4o",
    "AWS_REGION": "us-east-1",
}


@pytest.fixture(autouse=True, scope="session")
def apply_test_env_defaults():
    original = {k: os.environ.get(k) for k in _TEST_ENV_DEFAULTS}
    os.environ.update(_TEST_ENV_DEFAULTS)
    yield
    for k, v in original.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
