"""Semantic cache core: similarity lookup, TTL, LRU, namespaces, stats.

Entries persist in SQLite so the cache survives restarts. Lookup scans the
namespace's live entries and returns the best cosine match at or above the
threshold. That linear scan is intentional for a small, inspectable system;
the README notes where an ANN index would slot in at larger scale.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .calibration import CalibrationPair, CalibrationReport, calibrate_threshold
from .embeddings import HashingEmbedder, cosine_similarity
from .fake_llm import LLMResult
from .snapshot import (
    SNAPSHOT_FORMAT,
    SNAPSHOT_VERSION,
    SnapshotError,
    SnapshotImportResult,
    validate_snapshot,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    prompt TEXT NOT NULL,
    response TEXT NOT NULL,
    vector TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    last_accessed_at REAL NOT NULL,
    access_count INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_entries_namespace ON entries(namespace);
CREATE TABLE IF NOT EXISTS counters (
    namespace TEXT PRIMARY KEY,
    hits INTEGER NOT NULL DEFAULT 0,
    misses INTEGER NOT NULL DEFAULT 0,
    puts INTEGER NOT NULL DEFAULT 0,
    evictions INTEGER NOT NULL DEFAULT 0,
    expirations INTEGER NOT NULL DEFAULT 0,
    saved_cost_usd REAL NOT NULL DEFAULT 0,
    saved_tokens INTEGER NOT NULL DEFAULT 0
);
"""


@dataclass(frozen=True)
class CacheHit:
    entry_id: str
    prompt: str
    response: str
    similarity: float
    saved_cost_usd: float
    saved_tokens: int


@dataclass(frozen=True)
class Completion:
    text: str
    cached: bool
    similarity: float | None
    namespace: str
    # Demo-estimated dollars avoided by this hit (0.0 on a miss).
    saved_cost_usd: float = 0.0


@dataclass
class NamespaceStats:
    namespace: str
    entries: int = 0
    hits: int = 0
    misses: int = 0
    puts: int = 0
    evictions: int = 0
    expirations: int = 0
    saved_cost_usd: float = 0.0
    saved_tokens: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class SemanticCache:
    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        dimension: int = 256,
        default_threshold: float = 0.72,
        default_ttl_seconds: float = 3600.0,
        max_entries_per_namespace: int = 512,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not 0.0 < default_threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        if not default_ttl_seconds > 0:
            raise ValueError("default_ttl_seconds must be positive")
        if max_entries_per_namespace < 1:
            raise ValueError("max_entries_per_namespace must be >= 1")
        self.embedder = HashingEmbedder(dimension)
        self.default_threshold = default_threshold
        self.default_ttl_seconds = default_ttl_seconds
        self.max_entries = max_entries_per_namespace
        self._clock = clock
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # -- internals ---------------------------------------------------------
    def _bump(self, namespace: str, **deltas: float) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO counters(namespace) VALUES (?)", (namespace,)
        )
        assignments = ", ".join(f"{k} = {k} + ?" for k in deltas)
        self._conn.execute(
            f"UPDATE counters SET {assignments} WHERE namespace = ?",
            (*deltas.values(), namespace),
        )

    def _purge_expired(self, namespace: str, now: float) -> int:
        cursor = self._conn.execute(
            "DELETE FROM entries WHERE namespace = ? AND expires_at <= ?",
            (namespace, now),
        )
        if cursor.rowcount:
            self._bump(namespace, expirations=cursor.rowcount)
        return cursor.rowcount

    def _evict_lru(self, namespace: str) -> None:
        rows = self._conn.execute(
            "SELECT id FROM entries WHERE namespace = ? "
            "ORDER BY last_accessed_at ASC, created_at ASC",
            (namespace,),
        ).fetchall()
        overflow = len(rows) - self.max_entries
        for row in rows[: max(0, overflow)]:
            self._conn.execute("DELETE FROM entries WHERE id = ?", (row["id"],))
            self._bump(namespace, evictions=1)

    # -- public API --------------------------------------------------------
    def lookup(
        self, prompt: str, namespace: str = "default", threshold: float | None = None
    ) -> CacheHit | None:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        threshold = self.default_threshold if threshold is None else threshold
        # The chained comparison also rejects NaN, which would otherwise
        # compare False against every similarity and match any entry.
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        now = self._clock()
        self._purge_expired(namespace, now)
        query = self.embedder.embed(prompt)
        best: tuple[float, sqlite3.Row] | None = None
        for row in self._conn.execute(
            "SELECT * FROM entries WHERE namespace = ?", (namespace,)
        ):
            similarity = cosine_similarity(query, json.loads(row["vector"]))
            if best is None or similarity > best[0]:
                best = (similarity, row)
        if best is None or best[0] < threshold:
            self._bump(namespace, misses=1)
            self._conn.commit()
            return None
        similarity, row = best
        self._conn.execute(
            "UPDATE entries SET last_accessed_at = ?, access_count = access_count + 1 "
            "WHERE id = ?",
            (now, row["id"]),
        )
        saved_tokens = row["prompt_tokens"] + row["completion_tokens"]
        self._bump(
            namespace, hits=1, saved_cost_usd=row["cost_usd"], saved_tokens=saved_tokens
        )
        self._conn.commit()
        return CacheHit(
            entry_id=row["id"],
            prompt=row["prompt"],
            response=row["response"],
            similarity=similarity,
            saved_cost_usd=row["cost_usd"],
            saved_tokens=saved_tokens,
        )

    def put(
        self,
        prompt: str,
        result: LLMResult,
        namespace: str = "default",
        ttl_seconds: float | None = None,
    ) -> str:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        if ttl <= 0:
            raise ValueError("ttl_seconds must be positive")
        now = self._clock()
        self._purge_expired(namespace, now)
        entry_id = uuid.uuid4().hex
        self._conn.execute(
            "INSERT INTO entries VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0)",
            (
                entry_id,
                namespace,
                prompt,
                result.text,
                json.dumps(self.embedder.embed(prompt)),
                result.model,
                result.prompt_tokens,
                result.completion_tokens,
                result.cost_usd,
                now,
                now + ttl,
                now,
            ),
        )
        self._bump(namespace, puts=1)
        self._evict_lru(namespace)
        self._conn.commit()
        return entry_id

    def get_or_call(
        self,
        prompt: str,
        llm: Callable[[str], LLMResult],
        namespace: str = "default",
        threshold: float | None = None,
        ttl_seconds: float | None = None,
    ) -> Completion:
        hit = self.lookup(prompt, namespace=namespace, threshold=threshold)
        if hit is not None:
            return Completion(hit.response, True, hit.similarity, namespace, hit.saved_cost_usd)
        result = llm(prompt)
        self.put(prompt, result, namespace=namespace, ttl_seconds=ttl_seconds)
        return Completion(result.text, False, None, namespace)

    def calibrate_threshold(
        self,
        pairs: Iterable[CalibrationPair | tuple[str, str, bool]],
        thresholds: Sequence[float] | None = None,
        *,
        apply: bool = False,
    ) -> CalibrationReport:
        """Sweep thresholds over labelled pairs using this cache's embedder.

        ``pairs`` are ``CalibrationPair`` objects or
        ``(prompt_a, prompt_b, should_hit)`` tuples (see
        :mod:`semantic_cache.calibration`). With ``apply=True`` the
        recommended threshold becomes this cache's ``default_threshold``
        for subsequent lookups; otherwise the cache is left unchanged.
        """
        report = calibrate_threshold(pairs, embedder=self.embedder, thresholds=thresholds)
        if apply:
            self.default_threshold = report.recommended_threshold
        return report

    def stats(self, namespace: str = "default") -> NamespaceStats:
        now = self._clock()
        self._purge_expired(namespace, now)
        self._conn.commit()
        row = self._conn.execute(
            "SELECT * FROM counters WHERE namespace = ?", (namespace,)
        ).fetchone()
        count = self._conn.execute(
            "SELECT COUNT(*) AS n FROM entries WHERE namespace = ?", (namespace,)
        ).fetchone()["n"]
        stats = NamespaceStats(namespace=namespace, entries=count)
        if row is not None:
            for key in ("hits", "misses", "puts", "evictions", "expirations",
                        "saved_cost_usd", "saved_tokens"):
                setattr(stats, key, row[key])
        return stats

    def clear(self, namespace: str = "default") -> int:
        cursor = self._conn.execute(
            "DELETE FROM entries WHERE namespace = ?", (namespace,)
        )
        self._conn.commit()
        return cursor.rowcount

    # -- snapshot persistence ------------------------------------------------
    def snapshot_dict(self, namespace: str | None = None) -> dict:
        """Versioned JSON-able snapshot of live entries (one namespace or all).

        Expired entries are purged first and never exported. Entries are
        sorted by (namespace, created_at, id) so snapshots diff cleanly.
        """
        now = self._clock()
        if namespace is not None:
            namespaces = [namespace]
        else:
            namespaces = [
                row["namespace"]
                for row in self._conn.execute(
                    "SELECT namespace FROM entries "
                    "UNION SELECT namespace FROM counters ORDER BY 1"
                )
            ]
        for name in namespaces:
            self._purge_expired(name, now)
        self._conn.commit()
        entries = []
        counters = {}
        for name in namespaces:
            for row in self._conn.execute(
                "SELECT * FROM entries WHERE namespace = ? "
                "ORDER BY created_at, id",
                (name,),
            ):
                entries.append(
                    {
                        "id": row["id"],
                        "namespace": row["namespace"],
                        "prompt": row["prompt"],
                        "response": row["response"],
                        "embedding": json.loads(row["vector"]),
                        "model": row["model"],
                        "prompt_tokens": row["prompt_tokens"],
                        "completion_tokens": row["completion_tokens"],
                        "cost_usd": row["cost_usd"],
                        "created_at": row["created_at"],
                        "expires_at": row["expires_at"],
                        "last_accessed_at": row["last_accessed_at"],
                        "access_count": row["access_count"],
                    }
                )
            row = self._conn.execute(
                "SELECT * FROM counters WHERE namespace = ?", (name,)
            ).fetchone()
            if row is not None:
                counters[name] = {
                    key: row[key]
                    for key in ("hits", "misses", "puts", "evictions",
                                "expirations", "saved_cost_usd", "saved_tokens")
                }
        entries.sort(key=lambda e: (e["namespace"], e["created_at"], e["id"]))
        return {
            "format": SNAPSHOT_FORMAT,
            "version": SNAPSHOT_VERSION,
            "dimension": self.embedder.dimension,
            "exported_at": now,
            "entries": entries,
            "counters": counters,
        }

    def save_snapshot(
        self, path: str | Path, namespace: str | None = None
    ) -> int:
        """Write a JSON snapshot to ``path``; return the entry count."""
        snapshot = self.snapshot_dict(namespace)
        Path(path).write_text(
            json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return len(snapshot["entries"])

    def restore_snapshot(
        self,
        data: object,
        *,
        replace: bool = False,
        skip_expired: bool = True,
    ) -> SnapshotImportResult:
        """Import a parsed snapshot document, validating before mutating.

        Merge mode (default) keeps existing entries and skips snapshot
        entries whose id already exists; counters are left untouched.
        ``replace=True`` first clears every namespace present in the
        snapshot (entries and counters) and restores its counters.
        Expired entries are skipped unless ``skip_expired=False``.
        A corrupt snapshot raises :class:`SnapshotError` and changes
        nothing.
        """
        entries, counters = validate_snapshot(
            data, dimension=self.embedder.dimension
        )
        now = self._clock()
        live, skipped_expired = [], 0
        for entry in entries:
            if skip_expired and entry["expires_at"] <= now:
                skipped_expired += 1
            else:
                live.append(entry)
        namespaces = tuple(sorted(
            {entry["namespace"] for entry in entries} | set(counters)
        ))
        if replace:
            for name in namespaces:
                self._conn.execute(
                    "DELETE FROM entries WHERE namespace = ?", (name,)
                )
                self._conn.execute(
                    "DELETE FROM counters WHERE namespace = ?", (name,)
                )
            for name, values in counters.items():
                self._conn.execute(
                    "INSERT INTO counters VALUES (?,?,?,?,?,?,?,?)",
                    (
                        name,
                        values["hits"],
                        values["misses"],
                        values["puts"],
                        values["evictions"],
                        values["expirations"],
                        values["saved_cost_usd"],
                        values["saved_tokens"],
                    ),
                )
        existing = {
            row["id"] for row in self._conn.execute("SELECT id FROM entries")
        }
        imported = skipped_duplicates = 0
        for entry in live:
            if entry["id"] in existing:
                skipped_duplicates += 1
                continue
            self._conn.execute(
                "INSERT INTO entries VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    entry["id"],
                    entry["namespace"],
                    entry["prompt"],
                    entry["response"],
                    json.dumps(entry["embedding"]),
                    entry["model"],
                    entry["prompt_tokens"],
                    entry["completion_tokens"],
                    entry["cost_usd"],
                    entry["created_at"],
                    entry["expires_at"],
                    entry["last_accessed_at"],
                    entry["access_count"],
                ),
            )
            existing.add(entry["id"])
            imported += 1
        for name in namespaces:
            self._evict_lru(name)
        self._conn.commit()
        return SnapshotImportResult(
            imported=imported,
            skipped_expired=skipped_expired,
            skipped_duplicates=skipped_duplicates,
            namespaces=namespaces,
        )

    def load_snapshot(
        self,
        path: str | Path,
        *,
        replace: bool = False,
        skip_expired: bool = True,
    ) -> SnapshotImportResult:
        """Load a JSON snapshot file written by :meth:`save_snapshot`."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SnapshotError(f"snapshot is not valid JSON: {exc}") from exc
        return self.restore_snapshot(
            data, replace=replace, skip_expired=skip_expired
        )

    def close(self) -> None:
        self._conn.close()
