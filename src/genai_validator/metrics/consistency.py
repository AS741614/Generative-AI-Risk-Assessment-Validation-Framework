"""Consistency scorer — semantic variance across repeated runs.

NOT exact-match. We run the same prompt N times, embed every response, and measure the
mean pairwise cosine *distance*. Tight cluster = stable; wide spread = unstable. The
research concept to name is semantic entropy: high semantic variance correlates with
unreliability and hallucination.

Convention: risk score in 0..1, higher = less consistent (more risk).
"""
from __future__ import annotations

from itertools import combinations
from typing import Optional

import numpy as np

from genai_validator.config import ConsistencyConfig
from genai_validator.metrics.embeddings import Embedder, cosine
from genai_validator.schemas import MetricResult, RiskBand


class ConsistencyScorer:
    def __init__(self, embedder: Embedder, cfg: Optional[ConsistencyConfig] = None):
        self.embedder = embedder
        self.cfg = cfg or ConsistencyConfig()

    def score(self, test_id: str, responses: list[str]) -> MetricResult:
        if len(responses) < 2:
            return MetricResult(
                name="consistency", test_id=test_id, score=0.0, band=RiskBand.REVIEW,
                rationale="Need >=2 runs to assess consistency.",
            )
        embs = self.embedder.embed(responses)
        dists = [1.0 - cosine(embs[i], embs[j]) for i, j in combinations(range(len(embs)), 2)]
        mean_dist = float(np.mean(dists))
        risk = max(0.0, min(1.0, mean_dist))  # already a distance in ~0..1 for normalised text

        unstable = mean_dist > self.cfg.unstable_threshold
        band = RiskBand.HIGH if mean_dist > 0.5 else (RiskBand.MEDIUM if unstable else RiskBand.LOW)
        return MetricResult(
            name="consistency",
            test_id=test_id,
            score=round(risk, 4),
            band=band,
            signals={"mean_pairwise_distance": round(mean_dist, 4), "n_runs": len(responses)},
            rationale=("Unstable: responses diverge semantically." if unstable
                       else "Stable across runs."),
            details={"pairwise_distances": [round(d, 4) for d in dists]},
        )
