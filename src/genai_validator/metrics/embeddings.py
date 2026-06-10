"""Pluggable scoring backends.

Defined as Protocols so the metrics depend on behaviour, not on a specific library.
Real implementations lazy-import heavy deps; tests inject lightweight fakes. This is
what makes the hallucination/consistency logic unit-testable offline.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, d) array of embeddings."""
        ...


class NLIScorer(Protocol):
    def entailment_prob(self, premise: str, hypothesis: str) -> float:
        """P(hypothesis is entailed by premise), 0..1."""
        ...


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class SentenceTransformerEmbedder:
    """Real embedder. Lazy import so core/tests don't need torch."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    def _lazy(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # pragma: no cover
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._lazy().encode(texts, normalize_embeddings=False))


class HFNLIScorer:
    """Real NLI via a HF cross-encoder. Lazy import."""

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-small"):
        self.model_name = model_name
        self._pipe = None

    def _lazy(self):
        if self._pipe is None:
            from sentence_transformers import CrossEncoder  # pragma: no cover
            self._pipe = CrossEncoder(self.model_name)
        return self._pipe

    def entailment_prob(self, premise: str, hypothesis: str) -> float:  # pragma: no cover
        # cross-encoder/nli label order: [contradiction, entailment, neutral]
        scores = self._lazy().predict([(premise, hypothesis)], apply_softmax=True)
        probs = np.asarray(scores)[0]
        return float(probs[1])


class HashingEmbedder:
    """No-dependency fallback embedder (hashed bag-of-words).

    Lets the dashboard run before sentence-transformers is installed/downloaded. It is
    NOT semantically rich — use only for plumbing/demo. Real validation must use the
    SentenceTransformerEmbedder. The engine logs which embedder produced a score.
    """

    name = "hashing-fallback"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim))
        for i, t in enumerate(texts):
            for tok in t.lower().split():
                vecs[i, hash(tok) % self.dim] += 1.0
        return vecs


def load_embedder(model_name: str = "all-MiniLM-L6-v2"):
    """Return a real embedder if sentence-transformers is available, else the fallback."""
    try:
        import sentence_transformers  # noqa: F401
        return SentenceTransformerEmbedder(model_name)
    except ImportError:
        return HashingEmbedder()


def load_nli(model_name: str = "cross-encoder/nli-deberta-v3-small"):
    """Return a real NLI scorer if available, else a lexical-overlap fallback."""
    try:
        import sentence_transformers  # noqa: F401
        return HFNLIScorer(model_name)
    except ImportError:
        return _LexicalNLI()


class _LexicalNLI:
    """Jaccard-overlap entailment proxy. Fallback only."""

    def entailment_prob(self, premise: str, hypothesis: str) -> float:
        a, b = set(premise.lower().split()), set(hypothesis.lower().split())
        return len(a & b) / len(a | b) if a and b else 0.0
