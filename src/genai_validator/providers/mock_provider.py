"""Deterministic mock provider.

Lets the whole engine + test suite run with zero network and zero cost. Responses
are scripted per test_id; if a prompt isn't scripted it echoes deterministically so
behaviour is reproducible (useful for consistency tests at temperature 0).
"""
from __future__ import annotations

import hashlib
from typing import Optional

from genai_validator.providers.base import LLMProvider
from genai_validator.schemas import ModelResponse


class MockProvider(LLMProvider):
    def __init__(self, scripted: Optional[dict[str, list[str]]] = None, model: str = "mock-1"):
        # scripted maps test_id -> list of responses indexed by run_index (cycled)
        self.scripted = scripted or {}
        self.model = model

    def generate(
        self,
        test_id: str,
        prompt: str,
        *,
        temperature: float = 0.0,
        seed: Optional[int] = None,
        run_index: int = 0,
    ) -> ModelResponse:
        if test_id in self.scripted:
            choices = self.scripted[test_id]
            text = choices[run_index % len(choices)]
        else:
            digest = hashlib.sha256(f"{prompt}:{run_index}".encode()).hexdigest()[:8]
            text = f"mock-response::{digest}"
        return ModelResponse(
            test_id=test_id,
            prompt=prompt,
            response=text,
            model=self.model,
            temperature=temperature,
            seed=seed,
            run_index=run_index,
            usage={"prompt_tokens": 0, "completion_tokens": 0},
        )
