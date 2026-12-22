import pytest

from semantic_cache import FakeLLM, SemanticCache


@pytest.fixture
def clock():
    state = {"now": 1_000.0}
    return state, lambda: state["now"]


@pytest.fixture
def cache(clock):
    _, now = clock
    return SemanticCache(clock=now)


def test_miss_then_hit_on_paraphrase(cache):
    llm = FakeLLM()
    first = cache.get_or_call("How do I reset my password?", llm.complete)
    second = cache.get_or_call("password reset steps please", llm.complete)
    assert not first.cached and second.cached
    assert second.text == first.text
    assert llm.calls == 1


def test_unrelated_prompt_misses(cache):
    llm = FakeLLM()
    cache.get_or_call("How do I reset my password?", llm.complete)
    result = cache.get_or_call("What is the capital of Japan?", llm.complete)
    assert not result.cached
    assert llm.calls == 2


def test_threshold_can_reject_weak_match(cache):
    llm = FakeLLM()
    cache.get_or_call("refund policy", llm.complete)
    assert cache.lookup("refund policy", threshold=0.999) is not None
    assert cache.lookup("refund shipping", threshold=0.999) is None


def test_namespace_isolation(cache):
    llm = FakeLLM()
    cache.get_or_call("capital of France", llm.complete, namespace="trivia")
    result = cache.get_or_call("capital of France", llm.complete, namespace="support")
    assert not result.cached
    assert cache.stats("trivia").entries == 1
    assert cache.stats("support").entries == 1


def test_ttl_expiry(cache, clock):
    state, _ = clock
    llm = FakeLLM()
    cache.get_or_call("refund policy", llm.complete, ttl_seconds=60)
    state["now"] += 61
    result = cache.get_or_call("refund policy", llm.complete)
    assert not result.cached
    assert cache.stats().expirations == 1


def test_entry_alive_before_ttl(cache, clock):
    state, _ = clock
    llm = FakeLLM()
    cache.get_or_call("refund policy", llm.complete, ttl_seconds=60)
    state["now"] += 59
    assert cache.get_or_call("refund policy", llm.complete).cached


def test_lru_eviction(clock):
    _, now = clock
    cache = SemanticCache(max_entries_per_namespace=2, clock=now)
    llm = FakeLLM()
    cache.get_or_call("capital of France", llm.complete)
    cache.get_or_call("capital of Japan", llm.complete)
    cache.get_or_call("refund policy", llm.complete)  # evicts France (LRU)
    assert cache.stats().entries == 2
    assert cache.stats().evictions == 1
    assert cache.lookup("capital of France") is None


def test_hit_refreshes_lru(clock):
    state, now = clock
    cache = SemanticCache(max_entries_per_namespace=2, clock=now)
    llm = FakeLLM()
    cache.get_or_call("capital of France", llm.complete)
    state["now"] += 1
    cache.get_or_call("capital of Japan", llm.complete)
    state["now"] += 1
    assert cache.lookup("capital of France") is not None  # France now freshest
    cache.get_or_call("refund policy", llm.complete)      # evicts Japan
    assert cache.lookup("capital of Japan") is None
    assert cache.lookup("capital of France") is not None


def test_stats_count_hits_misses_and_savings(cache):
    llm = FakeLLM()
    cache.get_or_call("How do I reset my password?", llm.complete)
    cache.get_or_call("password reset steps", llm.complete)
    cache.get_or_call("support hours", llm.complete)
    stats = cache.stats()
    assert (stats.hits, stats.misses, stats.puts) == (1, 2, 2)
    assert stats.hit_rate == pytest.approx(1 / 3)
    assert stats.saved_cost_usd > 0
    assert stats.saved_tokens > 0


def test_persistence_across_instances(tmp_path):
    db = tmp_path / "cache.db"
    llm = FakeLLM()
    first = SemanticCache(db)
    first.get_or_call("capital of France", llm.complete)
    first.close()
    second = SemanticCache(db)
    hit = second.lookup("capital of France?")
    assert hit is not None and "Paris" in hit.response
    assert second.stats().hits == 1
    second.close()


def test_clear_namespace(cache):
    llm = FakeLLM()
    cache.get_or_call("refund policy", llm.complete)
    assert cache.clear() == 1
    assert cache.lookup("refund policy") is None


def test_empty_prompt_rejected(cache):
    with pytest.raises(ValueError):
        cache.lookup("   ")
    with pytest.raises(ValueError):
        cache.put("", FakeLLM().complete("x"))


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        SemanticCache(default_threshold=0)
    with pytest.raises(ValueError):
        SemanticCache(default_ttl_seconds=0)
    with pytest.raises(ValueError):
        SemanticCache(max_entries_per_namespace=0)


def test_invalid_lookup_threshold_rejected(cache):
    # NaN is the dangerous case: every similarity comparison against it is
    # False, so an unvalidated NaN threshold would match any entry.
    cache.get_or_call("refund policy", FakeLLM().complete)
    for bad in (0, -0.1, 1.01, float("nan")):
        with pytest.raises(ValueError):
            cache.lookup("refund policy", threshold=bad)


def test_invalid_threshold_never_calls_llm(cache):
    llm = FakeLLM()
    with pytest.raises(ValueError):
        cache.get_or_call("refund policy", llm.complete, threshold=float("nan"))
    assert llm.calls == 0
    assert cache.stats().entries == 0


def test_nonpositive_ttl_rejected(cache):
    with pytest.raises(ValueError):
        cache.put("refund policy", FakeLLM().complete("x"), ttl_seconds=0)


def test_fake_llm_is_deterministic():
    assert FakeLLM().complete("capital of France") == FakeLLM().complete("capital of France")
