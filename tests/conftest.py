import pytest

from support_agent.config import Settings
from support_agent.service import SupportService


@pytest.fixture
def settings(tmp_path, monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "OLLAMA_BASE_URL",
                "LLM_PROVIDERS", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(var, raising=False)
    return Settings(_env_file=None, llm_providers="offline", traces_dir=tmp_path / "traces")


@pytest.fixture
def service(settings):
    return SupportService(settings)
