"""Provider factory — resolves a config name to a concrete, cache-wrapped provider."""
from __future__ import annotations

from genai_validator.config import Config
from genai_validator.providers.base import LLMProvider
from genai_validator.providers.cache import CachingProvider
from genai_validator.providers.mock_provider import MockProvider


def build_provider(name: str, model: str, cfg: Config, *, cache: bool = True) -> LLMProvider:
    name = name.lower()
    if name == "openai":
        from genai_validator.providers.openai_provider import OpenAIProvider
        provider: LLMProvider = OpenAIProvider(model=model)
    elif name in ("gemini", "google"):
        from genai_validator.providers.gemini_provider import GeminiProvider
        provider = GeminiProvider(model=model)
    elif name == "mock":
        provider = MockProvider(model=model)
    else:
        raise ValueError(f"Unknown provider '{name}'. Use openai | gemini | mock.")
    return CachingProvider(provider, cache_dir=cfg.cache_dir) if cache else provider
