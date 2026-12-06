import pytest

from support_agent.config import Settings
from support_agent.service import SupportService

ENV_VARS = (
    "LLM_PROVIDERS", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "OPENAI_API_KEY", "OPENAI_MODEL",
    "OPENROUTER_API_KEY", "OPENROUTER_MODEL", "OPENROUTER_BASE_URL", "OLLAMA_BASE_URL", "OLLAMA_MODEL",
    "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST", "TEMPERATURE",
    "REQUEST_TIMEOUT_S", "MAX_MODEL_CALLS", "MAX_TOOL_CALLS", "REFUND_APPROVAL_THRESHOLD",
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Every test starts from the defaults, whatever the machine or CI job has set."""
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, llm_providers="offline", traces_dir=tmp_path / "traces")


@pytest.fixture
def service(settings):
    return SupportService(settings)
