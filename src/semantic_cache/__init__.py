"""Semantic cache for LLM responses (original, offline, no API keys)."""

from .cache import CacheHit, Completion, NamespaceStats, SemanticCache
from .embeddings import HashingEmbedder, cosine_similarity, tokenize
from .fake_llm import FakeLLM, LLMResult

__all__ = [
    "CacheHit",
    "Completion",
    "FakeLLM",
    "HashingEmbedder",
    "LLMResult",
    "NamespaceStats",
    "SemanticCache",
    "cosine_similarity",
    "tokenize",
]
