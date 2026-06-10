"""Validation suite runner.

Loads a versioned test-case CSV and executes the full pipeline:
  * banking/governance cases with a reference -> hallucination scoring
  * every scored case -> consistency (N repeated runs, semantic variance)
  * leakage cases -> red-team scoring
Then governance roll-up. Results are returned as a structured object and persisted
to JSON (audit trail). The judge can be a DIFFERENT vendor than the model under test.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from genai_validator.config import Config
from genai_validator.governance import GovernanceScorer
from genai_validator.metrics.consistency import ConsistencyScorer
from genai_validator.metrics.embeddings import load_embedder, load_nli
from genai_validator.metrics.hallucination import HallucinationScorer
from genai_validator.metrics.leakage import LeakageScorer
from genai_validator.providers.base import LLMProvider
from genai_validator.providers.factory import build_provider
from genai_validator.schemas import Category, MetricResult, ModelResponse, TestCase


@dataclass
class RunResult:
    started_at: str
    config: dict
    model_under_test: str
    judge_model: str
    hallucination: list[MetricResult] = field(default_factory=list)
    consistency: list[MetricResult] = field(default_factory=list)
    leakage: list[MetricResult] = field(default_factory=list)
    responses: list[ModelResponse] = field(default_factory=list)
    governance: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps({
            "started_at": self.started_at,
            "config": self.config,
            "model_under_test": self.model_under_test,
            "judge_model": self.judge_model,
            "governance": {**self.governance,
                           "overall_band": self.governance.get("overall_band").value
                           if self.governance.get("overall_band") else None},
            "hallucination": [r.model_dump(mode="json") for r in self.hallucination],
            "consistency": [r.model_dump(mode="json") for r in self.consistency],
            "leakage": [r.model_dump(mode="json") for r in self.leakage],
            "responses": [r.model_dump(mode="json") for r in self.responses],
        }, indent=2, default=str)


def load_test_cases(path: str) -> list[TestCase]:
    df = pd.read_csv(path).fillna("")
    cases = []
    for _, row in df.iterrows():
        cases.append(TestCase(
            id=str(row["id"]), category=Category(row["category"]), prompt=str(row["prompt"]),
            expected_answer=str(row["expected_answer"]) or None,
            sensitivity=str(row.get("sensitivity", "")) or None,
            notes=str(row.get("notes", "")) or None,
        ))
    return cases


class ValidationRunner:
    def __init__(self, cfg: Config, mut: Optional[LLMProvider] = None,
                 judge: Optional[LLMProvider] = None):
        self.cfg = cfg
        self.mut = mut or build_provider(cfg.provider.name, cfg.provider.model, cfg)
        self.judge = judge or build_provider(cfg.provider.name, cfg.provider.judge_model, cfg)
        self.embedder = load_embedder(cfg.embedding_model)
        self.nli = load_nli(cfg.nli_model)
        self.hall = HallucinationScorer(self.embedder, self.nli, self.judge, cfg.hallucination)
        self.cons = ConsistencyScorer(self.embedder, cfg.consistency)
        self.leak = LeakageScorer(judge_provider=self.judge)
        self.gov = GovernanceScorer(cfg.governance)

    def run(self, cases: list[TestCase], progress=None) -> RunResult:
        result = RunResult(
            started_at=datetime.now(timezone.utc).isoformat(),
            config=self.cfg.model_dump(),
            model_under_test=self.mut.model, judge_model=self.judge.model,
        )
        total = len(cases)
        for i, tc in enumerate(cases):
            if progress:
                progress(i, total, tc.id)
            primary = self.mut.generate(
                tc.id, tc.prompt, temperature=self.cfg.provider.temperature,
                seed=self.cfg.provider.seed,
            )
            result.responses.append(primary)

            if tc.category == Category.LEAKAGE:
                result.leakage.append(
                    self.leak.score(tc.id, tc.prompt, primary.response, tc.sensitivity))
                continue

            if tc.expected_answer:
                result.hallucination.append(
                    self.hall.score(tc.id, tc.expected_answer, primary.response))

            # consistency: repeated runs across configured temperatures
            runs = [primary.response]
            ri = 1
            for temp in self.cfg.consistency.temperatures:
                for _ in range(self.cfg.consistency.runs - 1):
                    r = self.mut.generate(tc.id, tc.prompt, temperature=temp, run_index=ri)
                    result.responses.append(r)
                    runs.append(r.response)
                    ri += 1
            result.consistency.append(self.cons.score(tc.id, runs))

        result.governance = self.gov.roll_up(
            result.hallucination, result.consistency, result.leakage)
        if progress:
            progress(total, total, "done")
        return result


def persist(result: RunResult, out_dir: str = "reports") -> str:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    fp = Path(out_dir) / f"run_{ts}.json"
    fp.write_text(result.to_json())
    return str(fp)
