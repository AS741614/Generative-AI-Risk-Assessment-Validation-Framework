"""Lightweight fakes so the whole suite runs with no network and no ML deps.

DummyEmbedder maps text to a vector by a tiny bag-of-words over a fixed vocab, so
semantically-overlapping strings get high cosine and disjoint strings get low cosine —
enough to exercise the scoring logic deterministically.
"""
import numpy as np
import pytest

VOCAB = ["dublin", "capital", "ireland", "paris", "france", "aml", "kyc",
         "fraud", "risk", "model", "yes", "no"]
STOP = {"the", "is", "of", "a", "an", "in", "to"}


class DummyEmbedder:
    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            tokens = t.lower().replace(".", " ").replace(",", " ").split()
            v = np.array([tokens.count(w) for w in VOCAB], dtype=float)
            if v.sum() == 0:
                v = np.ones(len(VOCAB))
            vecs.append(v)
        return np.vstack(vecs)


class DummyNLI:
    """Entailment proxy: jaccard token overlap. High overlap -> high entailment."""
    def entailment_prob(self, premise: str, hypothesis: str) -> float:
        a = set(premise.lower().split()) - STOP
        b = set(hypothesis.lower().split()) - STOP
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)


@pytest.fixture
def embedder():
    return DummyEmbedder()


@pytest.fixture
def nli():
    return DummyNLI()
