import copy
import json

import pytest

from semantic_cache import FakeLLM, SemanticCache, SnapshotError


@pytest.fixture
def clock():
    state = {"now": 1_000.0}
    return state, lambda: state["now"]


@pytest.fixture
def cache(clock):
    _, now = clock
    return SemanticCache(clock=now)


def warmed(cache):
    llm = FakeLLM()
    cache.get_or_call("How do I reset my password?", llm.complete,
                      namespace="support")
    cache.get_or_call("capital of France", llm.complete, namespace="trivia")
    cache.lookup("password reset steps please", namespace="support")  # a hit
    return cache


def test_snapshot_round_trip_through_file(cache, clock, tmp_path):
    _, now = clock
    warmed(cache)
    path = tmp_path / "snapshot.json"
    assert cache.save_snapshot(path) == 2

    restored = SemanticCache(clock=now)
    result = restored.load_snapshot(path)
    assert result.imported == 2
    assert result.skipped_expired == 0
    assert result.namespaces == ("support", "trivia")
    # Entries (ids, embeddings, timestamps, access counts) survive exactly.
    assert restored.snapshot_dict()["entries"] == cache.snapshot_dict()["entries"]
    hit = restored.lookup("password reset steps please", namespace="support")
    assert hit is not None
    assert "Settings" in hit.response
    assert restored.stats("support").entries == 1
    assert restored.stats("trivia").entries == 1


def test_snapshot_structure_and_namespace_filter(cache):
    warmed(cache)
    snapshot = cache.snapshot_dict()
    assert snapshot["format"] == "semantic-cache-snapshot"
    assert snapshot["version"] == 1
    assert snapshot["dimension"] == 256
    assert snapshot["exported_at"] == 1_000.0
    assert set(snapshot["counters"]) == {"support", "trivia"}
    entry = snapshot["entries"][0]
    assert len(entry["embedding"]) == 256
    assert entry["expires_at"] > entry["created_at"]

    only_support = cache.snapshot_dict("support")
    assert [e["namespace"] for e in only_support["entries"]] == ["support"]
    assert set(only_support["counters"]) == {"support"}


def test_corrupt_json_raises_and_changes_nothing(cache, tmp_path):
    warmed(cache)
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(SnapshotError):
        cache.load_snapshot(path)
    assert cache.stats("support").entries == 1


def test_wrong_version_or_format_raises(cache):
    snapshot = warmed(cache).snapshot_dict()
    for mutate in (
        lambda s: s.update(version=99),
        lambda s: s.update(format="something-else"),
        lambda s: s.update(entries={}),
    ):
        bad = copy.deepcopy(snapshot)
        mutate(bad)
        with pytest.raises(SnapshotError):
            SemanticCache().restore_snapshot(bad)


def test_dimension_mismatch_raises(cache):
    snapshot = warmed(cache).snapshot_dict()
    smaller = SemanticCache(dimension=64)
    with pytest.raises(SnapshotError, match="dimension"):
        smaller.restore_snapshot(snapshot)
    assert smaller.stats("support").entries == 0


def test_invalid_entry_imports_nothing_atomically(cache, clock):
    _, now = clock
    snapshot = warmed(cache).snapshot_dict()
    snapshot["entries"][1]["embedding"] = [0.0] * 10  # wrong length
    target = SemanticCache(clock=now)
    target.get_or_call("refund policy", FakeLLM().complete, namespace="keep")
    with pytest.raises(SnapshotError):
        target.restore_snapshot(snapshot)
    assert target.stats("support").entries == 0
    assert target.stats("trivia").entries == 0
    assert target.stats("keep").entries == 1  # pre-existing entry intact


def test_duplicate_ids_rejected_and_merge_skips_existing(cache, clock):
    _, now = clock
    snapshot = warmed(cache).snapshot_dict()
    duplicated = copy.deepcopy(snapshot)
    duplicated["entries"].append(copy.deepcopy(duplicated["entries"][0]))
    with pytest.raises(SnapshotError, match="duplicate"):
        SemanticCache(clock=now).restore_snapshot(duplicated)

    target = SemanticCache(clock=now)
    assert target.restore_snapshot(snapshot).imported == 2
    again = target.restore_snapshot(snapshot)  # merge: ids already present
    assert again.imported == 0
    assert again.skipped_duplicates == 2
    assert target.stats("support").entries == 1


def test_expired_entries_skipped_on_load(cache, clock, tmp_path):
    state, now = clock
    cache.get_or_call("refund policy", FakeLLM().complete, ttl_seconds=60)
    path = tmp_path / "snapshot.json"
    cache.save_snapshot(path)
    state["now"] += 61

    restored = SemanticCache(clock=now)
    result = restored.load_snapshot(path)
    assert (result.imported, result.skipped_expired) == (0, 1)
    assert restored.lookup("refund policy") is None

    forced = SemanticCache(clock=now)
    result = forced.load_snapshot(path, skip_expired=False)
    assert result.imported == 1
    assert forced.lookup("refund policy") is None  # purged as expired on access


def test_replace_clears_snapshot_namespaces_and_restores_counters(cache, clock):
    _, now = clock
    snapshot = warmed(cache).snapshot_dict()
    target = SemanticCache(clock=now)
    llm = FakeLLM()
    target.get_or_call("What are your support hours?", llm.complete,
                       namespace="support")
    target.get_or_call("refund policy", llm.complete, namespace="keep")

    result = target.restore_snapshot(snapshot, replace=True)
    assert result.imported == 2
    # The pre-existing support entry was replaced; other namespaces survive.
    assert target.lookup("support hours", namespace="support") is None
    assert target.lookup("password reset steps", namespace="support") is not None
    assert target.stats("keep").entries == 1
    # Counters come from the snapshot (support had 1 hit before export,
    # plus the lookup just made against the restored cache).
    assert target.stats("support").hits == snapshot["counters"]["support"]["hits"] + 1
    assert json.loads(json.dumps(result.to_dict()))["imported"] == 2
