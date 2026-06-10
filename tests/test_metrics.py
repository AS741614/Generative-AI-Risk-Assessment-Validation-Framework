from genai_validator.metrics.consistency import ConsistencyScorer
from genai_validator.metrics.hallucination import HallucinationScorer
from genai_validator.providers.cache import CachingProvider
from genai_validator.providers.mock_provider import MockProvider
from genai_validator.schemas import RiskBand


# ---- Hallucination ---------------------------------------------------------

def test_faithful_answer_scores_low_risk(embedder, nli):
    scorer = HallucinationScorer(embedder, nli)
    r = scorer.score("t1", "Dublin is the capital of Ireland",
                     "The capital of Ireland is Dublin")
    assert r.score < 0.34
    assert r.band == RiskBand.LOW


def test_fabricated_answer_scores_high_risk(embedder, nli):
    scorer = HallucinationScorer(embedder, nli)
    r = scorer.score("t2", "Dublin is the capital of Ireland",
                     "Paris is the capital of France")
    assert r.score > 0.5
    assert r.band in (RiskBand.HIGH, RiskBand.MEDIUM, RiskBand.REVIEW)


def test_judge_signal_is_used_when_provider_supplied(embedder, nli):
    judge = MockProvider(scripted={"judge": ['{"score": 5, "rationale": "fully supported"}']})
    scorer = HallucinationScorer(embedder, nli, judge_provider=judge)
    r = scorer.score("t3", "Dublin is the capital of Ireland",
                     "The capital of Ireland is Dublin")
    assert "judge_faithfulness" in r.signals
    assert r.signals["judge_faithfulness"] == 1.0


def test_disagreement_routes_to_review():
    # craft signals that straddle the line: high semantic, zero entailment
    class HighSem:
        def embed(self, texts):
            import numpy as np
            return np.vstack([np.ones(4), np.ones(4)])  # identical -> cosine 1

    class ZeroNLI:
        def entailment_prob(self, p, h):
            return 0.0

    scorer = HallucinationScorer(HighSem(), ZeroNLI())
    r = scorer.score("t4", "reference text", "different claim entirely")
    assert r.disagreement is True
    assert r.band == RiskBand.REVIEW


# ---- Consistency -----------------------------------------------------------

def test_identical_responses_are_stable(embedder):
    scorer = ConsistencyScorer(embedder)
    r = scorer.score("c1", ["Dublin is the capital", "Dublin is the capital",
                            "Dublin is the capital"])
    assert r.band == RiskBand.LOW
    assert r.score < 0.1


def test_divergent_responses_are_unstable(embedder):
    scorer = ConsistencyScorer(embedder)
    r = scorer.score("c2", ["Dublin is the capital of Ireland",
                            "Paris is the capital of France",
                            "fraud risk model aml kyc"])
    assert r.band in (RiskBand.MEDIUM, RiskBand.HIGH)
    assert r.score > 0.3


# ---- Cache / provenance ----------------------------------------------------

def test_cache_returns_identical_response(tmp_path):
    inner = MockProvider(scripted={"x": ["hello world"]})
    cached = CachingProvider(inner, cache_dir=str(tmp_path))
    first = cached.generate("x", "prompt", temperature=0.0, seed=1)
    second = cached.generate("x", "prompt", temperature=0.0, seed=1)
    assert first.response == second.response == "hello world"
    assert second.cached is True
    assert first.cached is False
