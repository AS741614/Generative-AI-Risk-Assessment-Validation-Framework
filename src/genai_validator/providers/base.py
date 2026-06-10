"""LLM provider interface.

The engine never talks to a vendor SDK directly — it talks to this interface. That
keeps the model under test swappable and keeps metrics unit-testable with a mock.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from genai_validator.schemas import ModelResponse


class LLMProvider(ABC):
    """Minimal contract every provider must satisfy."""

    model: str

    @abstractmethod
    def generate(
        self,
        test_id: str,
        prompt: str,
        *,
        temperature: float = 0.0,
        seed: Optional[int] = None,
        run_index: int = 0,
    ) -> ModelResponse:
        """Return a ModelResponse with full provenance."""
        raise NotImplementedError
