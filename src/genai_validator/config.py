"""Validation run configuration.

Loaded from YAML (config/default.yaml) so every run is declarative and versionable.
Weights, thresholds, and model settings are evidence inputs — they belong in config,
not buried in code.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field, model_validator


class ProviderConfig(BaseModel):
    name: str = "openai"               # swappable: openai | mock
    model: str = "gpt-4o-mini"
    judge_model: str = "gpt-4o-mini"   # LLM-as-judge can differ from model under test
    temperature: float = 0.0
    seed: Optional[int] = 42


class HallucinationConfig(BaseModel):
    # weights for the three triangulated signals; must sum to 1
    w_semantic: float = 0.34
    w_judge: float = 0.33
    w_nli: float = 0.33
    # banding thresholds on the 0..1 risk score
    medium_threshold: float = 0.34
    high_threshold: float = 0.67

    @model_validator(mode="after")
    def _check_weights(self):
        total = self.w_semantic + self.w_judge + self.w_nli
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"hallucination weights must sum to 1, got {total}")
        return self


class ConsistencyConfig(BaseModel):
    runs: int = 5
    temperatures: list[float] = Field(default_factory=lambda: [0.0, 0.7])
    unstable_threshold: float = 0.30   # mean pairwise semantic distance above this = unstable


class GovernanceConfig(BaseModel):
    # the weighted roll-up from the brief
    w_hallucination: float = 0.40
    w_consistency: float = 0.30
    w_leakage: float = 0.30
    medium_threshold: float = 0.34
    high_threshold: float = 0.67


class Config(BaseModel):
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    hallucination: HallucinationConfig = Field(default_factory=HallucinationConfig)
    consistency: ConsistencyConfig = Field(default_factory=ConsistencyConfig)
    governance: GovernanceConfig = Field(default_factory=GovernanceConfig)
    embedding_model: str = "all-MiniLM-L6-v2"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    cache_dir: str = "data/cache"

    @classmethod
    def load(cls, path: Optional[str] = None) -> "Config":
        path = path or os.getenv("GENAI_VALIDATOR_CONFIG", "config/default.yaml")
        p = Path(path)
        if not p.exists():
            return cls()
        with p.open() as f:
            return cls(**(yaml.safe_load(f) or {}))
