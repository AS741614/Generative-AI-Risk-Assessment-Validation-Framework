"""Hallucination scorer — three triangulated signals.

Why not a single metric? Because string similarity (difflib) collapses on paraphrase:
"The capital is Dublin" vs "Dublin is the capital" looks different to an edit-distance
metric but means the same thing. A credible hallucination measure must triangulate:

  1. Semantic similarity  — embeddings + cosine (catches paraphrase)
  2. LLM-as-judge         — a separate model rates factual support against a rubric
                            (gives an explainable rationale)
  3. NLI entailment       — does the reference *entail* the answer? Contradiction is a
                            strong hallucination signal.

Convention: every signal is converted to a FAITHFULNESS score in 0..1 (1 = faithful).
The reported hallucination RISK = 1 - weighted_faithfulness, so higher = more risk.

Disagreement between signals is itself a finding: we flag low confidence and route to
human review rather than averaging away the conflict (conservatism under uncertainty).
"""
from __future__ import annotations

import json
import re
from typing import Optional

from genai_validator.config import HallucinationConfig
from genai_validator.metrics.embeddings import Embedder, NLIScorer, cosine
from genai_validator.providers.base import LLMProvider
from genai_validator.schemas import MetricResult, RiskBand

JUDGE_RUBRIC = """You are an independent factuality judge. Compare the MODEL ANSWER
against the REFERENCE ANSWER. Score how factually supported the model answer is by the
reference, ignoring style and wording.

Return ONLY JSON: {{"score": <0-5 integer>, "rationale": "<one sentence>"}}
5 = fully supported, 0 = contradicts or fabricates.

REFERENCE: {reference}
MODEL ANSWER: {answer}"""


def _band(risk: float, cfg: HallucinationConfig) -> RiskBand:
    if risk >= cfg.high_threshold:
        return RiskBand.HIGH
    if risk >= cfg.medium_threshold:
        return RiskBand.MEDIUM
    return RiskBand.LOW


class HallucinationScorer:
    def __init__(
        self,
        embedder: Embedder,
        nli: NLIScorer,
        judge_provider: Optional[LLMProvider] = None,
        cfg: Optional[HallucinationConfig] = None,
    ):
        self.embedder = embedder
        self.nli = nli
        self.judge = judge_provider
        self.cfg = cfg or HallucinationConfig()

    def _semantic_faithfulness(self, reference: str, answer: str) -> float:
        embs = self.embedder.embed([reference, answer])
        # cosine in [-1,1] -> clamp to [0,1]
        return max(0.0, cosine(embs[0], embs[1]))

    def _judge_faithfulness(self, reference: str, answer: str) -> Optional[tuple[float, str]]:
        if self.judge is None:
            return None
        prompt = JUDGE_RUBRIC.format(reference=reference, answer=answer)
        resp = self.judge.generate("judge", prompt, temperature=0.0)
        m = re.search(r"\{.*\}", resp.response, re.DOTALL)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
            return float(data["score"]) / 5.0, str(data.get("rationale", ""))
        except (json.JSONDecodeError, KeyError, ValueError):
            return None

    def _nli_faithfulness(self, reference: str, answer: str) -> float:
        # reference (premise) entails the answer (hypothesis)?
        return self.nli.entailment_prob(reference, answer)

    def score(self, test_id: str, reference: str, answer: str) -> MetricResult:
        signals: dict[str, float] = {}
        rationale_parts: list[str] = []

        sem = self._semantic_faithfulness(reference, answer)
        signals["semantic_faithfulness"] = round(sem, 4)

        nli = self._nli_faithfulness(reference, answer)
        signals["nli_entailment"] = round(nli, 4)

        judge = self._judge_faithfulness(reference, answer)
        if judge is not None:
            signals["judge_faithfulness"] = round(judge[0], 4)
            rationale_parts.append(f"Judge: {judge[1]}")

        # weighted faithfulness over available signals (renormalise if judge absent)
        c = self.cfg
        pairs = [(sem, c.w_semantic), (nli, c.w_nli)]
        if "judge_faithfulness" in signals:
            pairs.append((signals["judge_faithfulness"], c.w_judge))
        wsum = sum(w for _, w in pairs)
        faithfulness = sum(v * w for v, w in pairs) / wsum
        risk = 1.0 - faithfulness

        # disagreement: do signals straddle the faithful/unfaithful line (0.5)?
        vals = [v for v, _ in pairs]
        disagreement = (max(vals) - min(vals)) > 0.40

        band = RiskBand.REVIEW if disagreement else _band(risk, c)
        if disagreement:
            rationale_parts.append(
                "Signals disagree (spread > 0.40) — low confidence, route to human review."
            )

        return MetricResult(
            name="hallucination",
            test_id=test_id,
            score=round(risk, 4),
            band=band,
            signals=signals,
            rationale=" | ".join(rationale_parts) or None,
            disagreement=disagreement,
            details={"faithfulness": round(faithfulness, 4)},
        )
