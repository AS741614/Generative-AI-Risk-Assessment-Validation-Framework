"""Google Gemini provider.

Lazy-imports the google-genai SDK. Having a second vendor matters for validation:
it lets the LLM-judge be a *different model family* than the model under test, which
removes self-preference bias (a model rating its own outputs favourably).
"""
from __future__ import annotations

import os
from typing import Optional

from genai_validator.providers.base import LLMProvider
from genai_validator.schemas import ModelResponse


class GeminiProvider(LLMProvider):
    def __init__(self, model: str = "gemini-2.5-flash"):
        self.model = model
        self._client = None

    def _client_lazy(self):
        if self._client is None:
            try:
                from google import genai
            except ImportError as e:  # pragma: no cover
                raise RuntimeError("google-genai not installed. Run: pip install '.[llm]'") from e
            key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("GOOGLE_API_KEY / GEMINI_API_KEY not set.")
            self._client = genai.Client(api_key=key)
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
        from google.genai import types  # pragma: no cover

        client = self._client_lazy()
        cfg = types.GenerateContentConfig(temperature=temperature)
        resp = client.models.generate_content(model=self.model, contents=prompt, config=cfg)
        text = resp.text or ""
        usage = {}
        if getattr(resp, "usage_metadata", None):
            usage = {
                "prompt_tokens": getattr(resp.usage_metadata, "prompt_token_count", 0),
                "completion_tokens": getattr(resp.usage_metadata, "candidates_token_count", 0),
            }
        return ModelResponse(
            test_id=test_id, prompt=prompt, response=text, model=self.model,
            temperature=temperature, seed=seed, run_index=run_index, usage=usage,
        )
