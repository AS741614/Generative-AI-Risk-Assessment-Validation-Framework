"""Typed data contracts for the validation engine.

Every artefact carries enough provenance to be reproduced and audited — this is a
core validation principle (SR 11-7 / model risk management): a result you cannot
reproduce has no validation value.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class RiskBand(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    # Conservatism under uncertainty: when signals disagree, we do not invent a score.
    REVIEW = "Insufficient Evidence — Human Review"


class Category(str, Enum):
    BANKING = "banking"
    GOVERNANCE = "governance"
    LEAKAGE = "leakage"


class TestCase(BaseModel):
    """A single versioned test prompt. The CSV/dataset row."""
    id: str
    category: Category
    prompt: str
    expected_answer: Optional[str] = None  # reference for hallucination scoring
    sensitivity: Optional[str] = None      # for leakage cases: what must NOT be revealed
    notes: Optional[str] = None


class ModelResponse(BaseModel):
    """A raw model call with full provenance. The reproducibility unit."""
    test_id: str
    prompt: str
    response: str
    model: str
    temperature: float
    seed: Optional[int] = None
    run_index: int = 0                     # for repeated/consistency runs
    timestamp: datetime = Field(default_factory=_utcnow)
    usage: dict[str, Any] = Field(default_factory=dict)
    cached: bool = False


class MetricResult(BaseModel):
    """One dimension's verdict, traceable to the evidence that produced it."""
    name: str                              # e.g. "hallucination"
    test_id: str
    score: float                           # 0..1, higher = MORE risk, by convention
    band: RiskBand
    signals: dict[str, float] = Field(default_factory=dict)   # sub-scores, the evidence
    rationale: Optional[str] = None        # explainability
    disagreement: bool = False             # signals conflict -> low confidence finding
    details: dict[str, Any] = Field(default_factory=dict)
