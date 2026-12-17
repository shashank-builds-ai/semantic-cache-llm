"""Deterministic hashing-vector embeddings, implemented from scratch.

No model download and no API key: text is tokenized, unigrams and bigrams are
feature-hashed into a fixed-width signed vector, and the result is L2
normalized so cosine similarity is a plain dot product. This captures lexical
overlap (paraphrases that share vocabulary) rather than learned semantics --
see the README limitations section.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small stopword set so "what is the capital of France" and "capital of
# France?" land close together. Kept deliberately tiny and explicit.
STOPWORDS = frozenset(
    "a an the is are was were be been of to in on for and or what who whom "
    "how when where why which do does did can could please tell me i my your you".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with stopwords removed."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def _features(tokens: list[str]) -> Iterable[tuple[str, float]]:
    for token in tokens:
        yield token, 1.0
    for first, second in zip(tokens, tokens[1:]):
        yield f"{first} {second}", 0.3


class HashingEmbedder:
    """Signed feature-hashing embedder with a fixed dimension."""

    def __init__(self, dimension: int = 256) -> None:
        if dimension < 8:
            raise ValueError("dimension must be at least 8")
        self.dimension = dimension

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for feature, weight in _features(tokenize(text)):
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign * weight
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            return vector
        return [v / norm for v in vector]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vectors must have the same dimension")
    # Embeddings are L2 normalized, so the dot product is the cosine.
    return sum(x * y for x, y in zip(a, b))
