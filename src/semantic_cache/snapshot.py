"""Portable JSON snapshots of cache entries.

SQLite already makes the cache survive restarts on one machine; a snapshot
is the portable form -- move a warmed cache to another host, seed a demo,
or diff what the cache holds -- as one versioned JSON document:

    {"format": "semantic-cache-snapshot", "version": 1, "dimension": 256,
     "exported_at": ..., "entries": [...], "counters": {...}}

Validation is strict and happens *before* anything is imported, so a
corrupt or incompatible snapshot never leaves a half-restored cache.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

SNAPSHOT_FORMAT = "semantic-cache-snapshot"
SNAPSHOT_VERSION = 1

_COUNTER_INT_FIELDS = ("hits", "misses", "puts", "evictions", "expirations",
                       "saved_tokens")
_ENTRY_STRING_FIELDS = ("id", "namespace", "prompt", "response", "model")
_ENTRY_INT_FIELDS = ("prompt_tokens", "completion_tokens", "access_count")
_ENTRY_TIME_FIELDS = ("created_at", "expires_at", "last_accessed_at")


class SnapshotError(ValueError):
    """A snapshot document is corrupt, malformed, or incompatible."""


@dataclass(frozen=True)
class SnapshotImportResult:
    imported: int
    skipped_expired: int
    skipped_duplicates: int
    namespaces: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "imported": self.imported,
            "skipped_expired": self.skipped_expired,
            "skipped_duplicates": self.skipped_duplicates,
            "namespaces": list(self.namespaces),
        }


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_entry(raw: Any, index: int, dimension: int) -> dict[str, Any]:
    where = f"entries[{index}]"
    if not isinstance(raw, dict):
        raise SnapshotError(f"{where} must be an object")
    entry: dict[str, Any] = {}
    for field_name in _ENTRY_STRING_FIELDS:
        value = raw.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise SnapshotError(f"{where}.{field_name} must be a non-empty string")
        entry[field_name] = value
    embedding = raw.get("embedding")
    if not isinstance(embedding, list) or len(embedding) != dimension:
        raise SnapshotError(
            f"{where}.embedding must be a list of {dimension} numbers"
        )
    if not all(_is_number(v) and math.isfinite(v) for v in embedding):
        raise SnapshotError(f"{where}.embedding must contain only finite numbers")
    entry["embedding"] = [float(v) for v in embedding]
    for field_name in _ENTRY_INT_FIELDS:
        value = raw.get(field_name)
        if not _is_count(value):
            raise SnapshotError(f"{where}.{field_name} must be a non-negative integer")
        entry[field_name] = value
    cost = raw.get("cost_usd")
    if not _is_number(cost) or not math.isfinite(cost) or cost < 0:
        raise SnapshotError(f"{where}.cost_usd must be a finite, non-negative number")
    entry["cost_usd"] = float(cost)
    for field_name in _ENTRY_TIME_FIELDS:
        value = raw.get(field_name)
        if not _is_number(value) or not math.isfinite(value):
            raise SnapshotError(f"{where}.{field_name} must be a finite timestamp")
        entry[field_name] = float(value)
    if entry["expires_at"] <= entry["created_at"]:
        raise SnapshotError(f"{where}.expires_at must be after created_at")
    return entry


def _validate_counters(raw: Any) -> dict[str, dict[str, Any]]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SnapshotError("counters must be an object keyed by namespace")
    counters: dict[str, dict[str, Any]] = {}
    for namespace, values in raw.items():
        if not isinstance(namespace, str) or not namespace.strip():
            raise SnapshotError("counter namespaces must be non-empty strings")
        if not isinstance(values, dict):
            raise SnapshotError(f"counters[{namespace!r}] must be an object")
        cleaned: dict[str, Any] = {}
        for field_name in _COUNTER_INT_FIELDS:
            value = values.get(field_name, 0)
            if not _is_count(value):
                raise SnapshotError(
                    f"counters[{namespace!r}].{field_name} must be a "
                    "non-negative integer"
                )
            cleaned[field_name] = value
        saved = values.get("saved_cost_usd", 0.0)
        if not _is_number(saved) or not math.isfinite(saved) or saved < 0:
            raise SnapshotError(
                f"counters[{namespace!r}].saved_cost_usd must be a finite, "
                "non-negative number"
            )
        cleaned["saved_cost_usd"] = float(saved)
        counters[namespace] = cleaned
    return counters


def validate_snapshot(
    data: Any, *, dimension: int
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Validate a parsed snapshot document; return (entries, counters).

    Raises :class:`SnapshotError` on any problem. Nothing is mutated, so
    callers can validate fully before importing a single entry.
    """
    if not isinstance(data, dict):
        raise SnapshotError("snapshot must be a JSON object")
    if data.get("format") != SNAPSHOT_FORMAT:
        raise SnapshotError(f"snapshot format must be {SNAPSHOT_FORMAT!r}")
    version = data.get("version")
    if version != SNAPSHOT_VERSION or isinstance(version, bool):
        raise SnapshotError(
            f"unsupported snapshot version {version!r}; "
            f"this build reads version {SNAPSHOT_VERSION}"
        )
    snap_dimension = data.get("dimension")
    if snap_dimension != dimension or isinstance(snap_dimension, bool):
        raise SnapshotError(
            f"snapshot dimension {snap_dimension!r} does not match "
            f"cache dimension {dimension}"
        )
    exported_at = data.get("exported_at")
    if exported_at is not None and (
        not _is_number(exported_at) or not math.isfinite(exported_at)
    ):
        raise SnapshotError("exported_at must be a finite timestamp")
    raw_entries = data.get("entries")
    if not isinstance(raw_entries, list):
        raise SnapshotError("entries must be a list")
    entries = [
        _validate_entry(raw, index, dimension)
        for index, raw in enumerate(raw_entries)
    ]
    seen: set[str] = set()
    for entry in entries:
        if entry["id"] in seen:
            raise SnapshotError(f"duplicate entry id {entry['id']!r} in snapshot")
        seen.add(entry["id"])
    return entries, _validate_counters(data.get("counters"))
