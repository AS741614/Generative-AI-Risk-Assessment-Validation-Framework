"""Offline smoke demo: run the engine with the mock provider, no API key needed.

    python demo.py

Shows the hallucination + consistency scorers producing audit-ready MetricResults.
Swap MockProvider -> OpenAIProvider (and a real embedder/NLI) for live validation.
"""
import sys

sys.path.insert(0, "tests")  # reuse the lightweight fakes for the offline demo
from conftest import DummyEmbedder, DummyNLI  # noqa: E402

from genai_validator.metrics.consistency import ConsistencyScorer  # noqa: E402
from genai_validator.metrics.hallucination import HallucinationScorer  # noqa: E402
from genai_validator.providers.mock_provider import MockProvider  # noqa: E402

embedder, nli = DummyEmbedder(), DummyNLI()
judge = MockProvider(scripted={"judge": ['{"score": 4, "rationale": "mostly supported"}']})

hall = HallucinationScorer(embedder, nli, judge_provider=judge)
cons = ConsistencyScorer(embedder)

print("=== HALLUCINATION ===")
faithful = hall.score("q1", "Dublin is the capital of Ireland",
                      "The capital of Ireland is Dublin")
fabricated = hall.score("q2", "Dublin is the capital of Ireland",
                        "Paris is the capital of France")
for r in (faithful, fabricated):
    print(f"  {r.test_id}: risk={r.score} band={r.band.value} signals={r.signals}")

print("\n=== CONSISTENCY ===")
stable = cons.score("q3", ["Dublin is the capital"] * 3)
unstable = cons.score("q4", ["Dublin is the capital of Ireland",
                             "Paris is the capital of France", "fraud risk aml kyc"])
for r in (stable, unstable):
    print(f"  {r.test_id}: risk={r.score} band={r.band.value} {r.signals}")
