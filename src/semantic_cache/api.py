"""FastAPI surface over the semantic cache, backed by the fake LLM.

Run with: uvicorn semantic_cache.api:app --app-dir src
The demo cost figures are invented estimates, labelled in every response.
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .cache import SemanticCache
from .fake_llm import FakeLLM

app = FastAPI(title="Semantic Cache for LLM Responses", version="0.1.0")
cache = SemanticCache()
llm = FakeLLM()


class CompleteRequest(BaseModel):
    prompt: str = Field(min_length=1)
    namespace: str = "default"
    threshold: float | None = Field(default=None, gt=0, le=1)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm_calls": llm.calls}


@app.post("/v1/complete")
def complete(request: CompleteRequest) -> dict:
    result = cache.get_or_call(
        request.prompt, llm.complete,
        namespace=request.namespace, threshold=request.threshold,
    )
    return {
        "response": result.text,
        "cached": result.cached,
        "similarity": result.similarity,
        "namespace": result.namespace,
        "estimated_saved_cost_usd": result.saved_cost_usd,
        "cost_note": "demo estimate from invented pricing, not a real provider bill",
    }


@app.get("/v1/stats")
def stats(namespace: str = "default") -> dict:
    s = cache.stats(namespace)
    return {
        "namespace": s.namespace,
        "entries": s.entries,
        "hits": s.hits,
        "misses": s.misses,
        "hit_rate": round(s.hit_rate, 4),
        "puts": s.puts,
        "evictions": s.evictions,
        "expirations": s.expirations,
        "estimated_saved_cost_usd": round(s.saved_cost_usd, 6),
        "estimated_saved_tokens": s.saved_tokens,
        "cost_note": "demo estimate from invented pricing, not a real provider bill",
    }


@app.delete("/v1/namespaces/{namespace}")
def clear_namespace(namespace: str) -> dict:
    return {"namespace": namespace, "cleared": cache.clear(namespace)}
