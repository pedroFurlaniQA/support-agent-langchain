"""Provider selection: all available, one, or a chosen order, with a clear error otherwise."""
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from support_agent.config import Settings
from support_agent.llm import NoProviderError, Provider, build_model, choose, detect
from support_agent.offline import ScriptedChatModel


def make(**kwargs):
    return Settings(_env_file=None, **kwargs)


def providers(*available):
    names = ("anthropic", "openai", "openrouter", "ollama", "offline")
    return [Provider(n, f"{n}-model", n in available or n == "offline", "test") for n in names]


def names(chain):
    return [p.name for p in chain]


def test_auto_with_no_credentials_runs_offline():
    assert names(choose(make(), providers())) == ["offline"]


def test_auto_uses_every_available_provider_in_priority_order():
    chain = choose(make(), providers("ollama", "anthropic", "openrouter"))
    assert names(chain) == ["anthropic", "openrouter", "ollama"]


def test_auto_never_adds_offline_behind_a_real_provider():
    assert "offline" not in names(choose(make(), providers("openai")))


def test_an_explicit_list_sets_the_order_and_skips_what_is_missing():
    chain = choose(make(llm_providers="ollama,anthropic,openai"), providers("anthropic", "ollama"))
    assert names(chain) == ["ollama", "anthropic"]


def test_a_single_provider_can_be_forced():
    assert names(choose(make(llm_providers="openrouter"), providers("anthropic", "openrouter"))) == ["openrouter"]


def test_an_explicit_list_with_nothing_available_fails_loudly():
    with pytest.raises(NoProviderError, match="anthropic"):
        choose(make(llm_providers="anthropic"), providers())


def test_unknown_provider_names_are_rejected():
    with pytest.raises(ValidationError):
        make(llm_providers="anthropic,gemini")


def test_detect_reads_credentials_without_calling_any_api():
    found = {p.name: p for p in detect(make(anthropic_api_key="k", openrouter_api_key="k"), probe_ollama=False)}
    assert found["anthropic"].available and found["openrouter"].available
    assert not found["openai"].available and not found["ollama"].available
    assert found["offline"].available


@pytest.mark.parametrize("name, cls", [
    ("anthropic", ChatAnthropic), ("openai", ChatOpenAI), ("openrouter", ChatOpenAI),
    ("ollama", ChatOllama), ("offline", ScriptedChatModel),
])
def test_each_provider_builds_its_langchain_chat_model(name, cls):
    settings = make(anthropic_api_key="k", openai_api_key="k", openrouter_api_key="k")
    model = build_model(Provider(name, "some-model", True, "test"), settings)
    assert isinstance(model, cls)


def test_openrouter_points_the_openai_client_at_openrouter():
    settings = make(openrouter_api_key="k")
    model = build_model(Provider("openrouter", "openrouter/auto", True, "test"), settings)
    assert "openrouter.ai" in str(model.openai_api_base)
