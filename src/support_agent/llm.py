"""Provider selection: use every LLM the user has, or just one, with fallback between them.

`LLM_PROVIDERS=auto` builds a chain from every provider whose credentials are present, in
the order below. A comma list (`ollama,anthropic`) uses only those, in that order. When
nothing is available, `auto` falls back to the offline scripted model so the app still
runs; an explicit list fails loudly instead, because silently answering with canned text in
production would be worse than an error.
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass

from langchain_core.language_models.chat_models import BaseChatModel

from .config import Settings
from .offline import ScriptedChatModel

PRIORITY = ("anthropic", "openai", "openrouter", "ollama")
DEFAULT_OLLAMA_URL = "http://localhost:11434"


@dataclass(frozen=True)
class Provider:
    name: str
    model: str
    available: bool
    reason: str


class NoProviderError(RuntimeError):
    pass


def _ollama_url(settings: Settings) -> str:
    return settings.ollama_base_url or DEFAULT_OLLAMA_URL


def _ollama_running(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/api/tags", timeout=0.5) as response:
            return response.status == 200
    except OSError:
        return False


def detect(settings: Settings, probe_ollama: bool = True) -> list[Provider]:
    """Every known provider, and whether it can be used right now."""
    found = [
        Provider("anthropic", settings.anthropic_model, bool(settings.anthropic_api_key),
                 "ANTHROPIC_API_KEY set" if settings.anthropic_api_key else "ANTHROPIC_API_KEY not set"),
        Provider("openai", settings.openai_model, bool(settings.openai_api_key),
                 "OPENAI_API_KEY set" if settings.openai_api_key else "OPENAI_API_KEY not set"),
        Provider("openrouter", settings.openrouter_model, bool(settings.openrouter_api_key),
                 "OPENROUTER_API_KEY set" if settings.openrouter_api_key else "OPENROUTER_API_KEY not set"),
    ]
    url = _ollama_url(settings)
    running = probe_ollama and _ollama_running(url)
    found.append(Provider("ollama", settings.ollama_model, running,
                          f"server answering at {url}" if running else f"no server at {url}"))
    found.append(Provider("offline", "offline-scripted", True, "always available, no network"))
    return found


def choose(settings: Settings, providers: list[Provider]) -> list[Provider]:
    """The ordered chain to use: first is primary, the rest are fallbacks."""
    by_name = {p.name: p for p in providers}
    if settings.llm_providers == "auto":
        chain = [by_name[n] for n in PRIORITY if by_name[n].available]
        return chain or [by_name["offline"]]
    wanted = settings.llm_providers.split(",")
    chain = [by_name[n] for n in wanted if by_name[n].available]
    if not chain:
        reasons = "; ".join(f"{n}: {by_name[n].reason}" for n in wanted)
        raise NoProviderError(f"none of LLM_PROVIDERS={settings.llm_providers} is available ({reasons})")
    return chain


def build_model(provider: Provider, settings: Settings) -> BaseChatModel:
    common = {"temperature": settings.temperature}
    if provider.name == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=provider.model, api_key=settings.anthropic_api_key,
                             timeout=settings.request_timeout_s, max_retries=1, **common)
    if provider.name == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=provider.model, api_key=settings.openai_api_key,
                          timeout=settings.request_timeout_s, max_retries=1, **common)
    if provider.name == "openrouter":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=provider.model, api_key=settings.openrouter_api_key,
                          base_url=settings.openrouter_base_url,
                          timeout=settings.request_timeout_s, max_retries=1, **common)
    if provider.name == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=provider.model, base_url=_ollama_url(settings), **common)
    if provider.name == "offline":
        return ScriptedChatModel()
    raise ValueError(f"unknown provider {provider.name}")
