"""Semantic cache for LLM responses (original, offline, no API keys)."""

from .cache import CacheHit, Completion, NamespaceStats, SemanticCache
from .embeddings import HashingEmbedder, cosine_similarity, tokenize
from .fake_llm import FakeLLM, LLMResult
from .snapshot import SNAPSHOT_VERSION, SnapshotError, SnapshotImportResult

__all__ = [
    "CacheHit",
    "Completion",
    "FakeLLM",
    "HashingEmbedder",
    "LLMResult",
    "NamespaceStats",
    "SNAPSHOT_VERSION",
    "SnapshotError",
    "SnapshotImportResult",
    "SemanticCache",
    "cosine_similarity",
    "tokenize",
]
