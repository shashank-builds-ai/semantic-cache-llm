from fastapi.testclient import TestClient

from semantic_cache.api import app

client = TestClient(app)


def test_health():
    body = client.get("/health").json()
    assert body["status"] == "ok"


def test_complete_miss_then_hit():
    client.delete("/v1/namespaces/api-test")
    first = client.post(
        "/v1/complete",
        json={"prompt": "How do I reset my password?", "namespace": "api-test"},
    ).json()
    second = client.post(
        "/v1/complete",
        json={"prompt": "password reset steps", "namespace": "api-test"},
    ).json()
    assert first["cached"] is False
    assert second["cached"] is True
    assert second["similarity"] >= 0.72
    assert "demo estimate" in second["cost_note"]


def test_stats_endpoint():
    body = client.get("/v1/stats", params={"namespace": "api-test"}).json()
    assert body["hits"] >= 1
    assert 0 <= body["hit_rate"] <= 1


def test_clear_namespace_endpoint():
    client.post("/v1/complete", json={"prompt": "refund policy", "namespace": "wipe"})
    body = client.delete("/v1/namespaces/wipe").json()
    assert body["cleared"] == 1


def test_empty_prompt_is_422():
    assert client.post("/v1/complete", json={"prompt": ""}).status_code == 422
