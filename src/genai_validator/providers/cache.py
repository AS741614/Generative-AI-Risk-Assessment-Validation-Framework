"""Caching provider wrapper = the provenance/audit layer.

Wraps any LLMProvider. Every call is keyed by (model, prompt, temperature, seed,
run_index) and persisted to disk as JSON. Benefits:
  * Reproducibility — re-running a validation returns identical evidence.
  * Cost control — no repeated paid calls.
  * Audit trail — raw outputs are logged, not just scores.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

from genai_validator.providers.base import LLMProvider
from genai_validator.schemas import ModelResponse


class CachingProvider(LLMProvider):
    def __init__(self, inner: LLMProvider, cache_dir: str = "data/cache"):
        self.inner = inner
        self.model = inner.model
        self.cache_path = Path(cache_dir)
        self.cache_path.mkdir(parents=True, exist_ok=True)

    def _key(self, prompt: str, temperature: float, seed: Optional[int], run_index: int) -> str:
        raw = f"{self.model}|{temperature}|{seed}|{run_index}|{prompt}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def generate(
        self,
        test_id: str,
        prompt: str,
        *,
        temperature: float = 0.0,
        seed: Optional[int] = None,
        run_index: int = 0,
    ) -> ModelResponse:
        key = self._key(prompt, temperature, seed, run_index)
        fp = self.cache_path / f"{key}.json"
        if fp.exists():
            data = json.loads(fp.read_text())
            data["cached"] = True
            return ModelResponse(**data)
        resp = self.inner.generate(
            test_id, prompt, temperature=temperature, seed=seed, run_index=run_index
        )
        fp.write_text(resp.model_dump_json())
        return resp
