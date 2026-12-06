"""Settings, read from environment variables (and `.env`), validated once."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]

KNOWN_PROVIDERS = ("anthropic", "openai", "openrouter", "ollama", "offline")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Which providers to use, in priority order. "auto" = every provider whose
    # credentials are present, then nothing else. "offline" = scripted model, no network.
    llm_providers: str = "auto"

    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-5-5"

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    openrouter_api_key: str | None = None
    openrouter_model: str = "openrouter/auto"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    ollama_base_url: str | None = None
    ollama_model: str = "llama3.1"

    temperature: float = Field(0.0, ge=0.0, le=1.0)
    request_timeout_s: float = Field(30.0, gt=0)
    max_model_calls: int = Field(6, ge=1, le=50)
    max_tool_calls: int = Field(6, ge=1, le=50)

    # Refunds above this amount pause for a human decision.
    refund_approval_threshold: float = Field(50.0, ge=0)

    data_dir: Path = ROOT / "data"
    traces_dir: Path = ROOT / "traces"
    prices_file: Path = ROOT / "config" / "prices.json"

    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    @field_validator("llm_providers")
    @classmethod
    def _check_providers(cls, value: str) -> str:
        value = value.strip().lower()
        if value == "auto":
            return value
        names = [n.strip() for n in value.split(",") if n.strip()]
        unknown = [n for n in names if n not in KNOWN_PROVIDERS]
        if not names or unknown:
            raise ValueError(
                f"LLM_PROVIDERS must be 'auto' or a comma list of {', '.join(KNOWN_PROVIDERS)}; "
                f"got {value!r}"
            )
        return ",".join(names)

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
