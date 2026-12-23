"""Semantic cache for LLM responses (original, offline, no API keys)."""

from .calibration import (
    CalibrationPair,
    CalibrationReport,
    ThresholdPoint,
    calibrate_threshold,
)
from .cache import CacheHit, Completion, NamespaceStats, SemanticCache
from .embeddings import HashingEmbedder, cosine_similarity, tokenize
from .fake_llm import FakeLLM, LLMResult
from .snapshot import SNAPSHOT_VERSION, SnapshotError, SnapshotImportResult

__all__ = [
    "CacheHit",
    "CalibrationPair",
    "CalibrationReport",
    "Completion",
    "FakeLLM",
    "HashingEmbedder",
    "LLMResult",
    "NamespaceStats",
    "SNAPSHOT_VERSION",
    "SnapshotError",
    "SnapshotImportResult",
    "ThresholdPoint",
    "SemanticCache",
    "calibrate_threshold",
    "cosine_similarity",
    "tokenize",
]
