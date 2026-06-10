"""OpenAI provider.

Lazy-imports the SDK so the core engine and tests never require it. Reads the key
from the environment (OPENAI_API_KEY); the key is never passed around in code or logs.
"""
from __future__ import annotations

import os
from typing import Optional

from genai_validator.providers.base import LLMProvider
from genai_validator.schemas import ModelResponse


class OpenAIProvider(LLMProvider):
    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self._client = None

    def _client_lazy(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as e:  # pragma: no cover
                raise RuntimeError(
                    "openai not installed. Run: pip install '.[llm]'"
                ) from e
            if not os.getenv("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY not set. Copy .env.example to .env.")
            self._client = OpenAI()
        return self._client

    def generate(
        self,
        test_id: str,
        prompt: str,
        *,
        temperature: float = 0.0,
        seed: Optional[int] = None,
        run_index: int = 0,
    ) -> ModelResponse:
        client = self._client_lazy()
        kwargs = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
        if seed is not None:
            kwargs["seed"] = seed
        resp = client.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        usage = {}
        if resp.usage:
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
            }
        return ModelResponse(
            test_id=test_id,
            prompt=prompt,
            response=text,
            model=self.model,
            temperature=temperature,
            seed=seed,
            run_index=run_index,
            usage=usage,
        )
