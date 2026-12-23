# Semantic Cache for LLM Responses

A small, original Python semantic cache: paraphrased prompts reuse a previous
LLM answer instead of paying for a new call. Embeddings are hashing vectors
built from scratch, entries persist in SQLite, and everything runs offline
with a deterministic fake LLM — no API keys, no model downloads.

> **Honest labelling:** the fake LLM, its answers, and all dollar figures are
> invented demo data. Saved-cost numbers use a made-up price
> ($0.002 / 1K tokens) purely to show the accounting shape; they are not a
> real provider bill or a measured production saving.

## What it does

- **Hashing-vector embeddings from scratch** — tokenize, drop stopwords,
  feature-hash unigrams + bigrams into a 256-dim signed vector, L2-normalize.
- **Cosine similarity search** with a configurable threshold (default `0.72`,
  tuned so paraphrases hit and different topics miss on the demo set).
- **TTL expiry** per entry, purged lazily on access.
- **LRU eviction** per namespace (`max_entries_per_namespace`, default 512);
  a hit refreshes recency.
- **Per-namespace isolation** — the same prompt in two namespaces is two
  independent entries (e.g. per tenant, per product surface).
- **Hit/miss + estimated saved-cost stats** persisted alongside entries:
  hits, misses, hit rate, evictions, expirations, estimated saved tokens and
  demo dollars.
- **SQLite persistence** — entries and counters survive restarts.
- **JSON snapshots** — export/import a warmed cache as one versioned,
  validated JSON document (embeddings, responses, metadata, timestamps,
  counters) to move it between hosts or seed a demo.
- **Threshold calibration** — sweep candidate thresholds over labelled
  prompt pairs (should-hit / should-miss) and get precision/recall/F1 per
  threshold plus a recommendation, instead of guessing the cut-off.
- **FastAPI endpoints + Python API + CLI demo.**

## Architecture

```text
prompt ──► HashingEmbedder ──► cosine scan (namespace, live entries)
                                    │ best ≥ threshold?
                          ┌─────────┴─────────┐
                         hit                 miss
                          │                   │
                 return stored answer    call LLM ──► store (TTL, LRU)
                          │                   │
                 stats: hits, saved $   stats: misses, puts
```

Lookup is a linear scan over one namespace's live entries. That keeps the
system small and inspectable; at larger scale an ANN index (or a vector
database) would replace the scan behind the same `lookup()` contract.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest          # 49 tests
semantic-cache-demo       # offline CLI demo
uvicorn semantic_cache.api:app --app-dir src   # http://127.0.0.1:8000/docs
```

Python API:

```python
from semantic_cache import FakeLLM, SemanticCache

cache = SemanticCache("cache.db")          # or ":memory:"
llm = FakeLLM()                            # swap in any callable -> LLMResult
cache.get_or_call("How do I reset my password?", llm.complete, namespace="support")
hit = cache.get_or_call("password reset steps", llm.complete, namespace="support")
print(hit.cached, hit.similarity, hit.text)   # True 0.776 ...
print(cache.stats("support"))                  # hits, hit_rate, saved estimate
```

HTTP API:

```bash
curl -X POST localhost:8000/v1/complete \
  -H 'content-type: application/json' \
  -d '{"prompt": "password reset steps", "namespace": "support"}'
curl 'localhost:8000/v1/stats?namespace=support'
curl -X DELETE localhost:8000/v1/namespaces/support
```

## Demo output

```text
Semantic cache demo (fake LLM, invented demo pricing)

[MISS] (support) 'How do I reset my password?'
       -> Open Settings > Security > Reset password, then follow the email link.
[HIT ] (support) 'password reset steps please' sim=0.776
       -> Open Settings > Security > Reset password, then follow the email link.
[MISS] (support) 'What is your refund policy?'
       -> Refunds are issued to the original payment method within 5-10 business days.
[HIT ] (support) 'refund policy details' sim=0.811
       -> Refunds are issued to the original payment method within 5-10 business days.
[MISS] (support) 'What are your support hours?'
       -> Support is available Monday to Friday, 9am-6pm Eastern.
[MISS] (trivia) 'What is the capital of France?'
       -> The capital of France is Paris.
[HIT ] (trivia) 'capital of France?' sim=1.000
       -> The capital of France is Paris.
[MISS] (support) 'What is the capital of France?'
       -> The capital of France is Paris.

LLM calls made: 5 of 8 prompts
support: entries=4 hits=2 misses=4 hit_rate=33% estimated_saved=$0.000092 (demo pricing) saved_tokens=46
trivia: entries=1 hits=1 misses=1 hit_rate=50% estimated_saved=$0.000032 (demo pricing) saved_tokens=16
```

Note the last line: the identical France prompt misses in `support` because
namespaces are isolated — a cached trivia answer never leaks into support.

## Project layout

```text
src/semantic_cache/
  embeddings.py   hashing-vector embedder + cosine similarity
  cache.py        SemanticCache: lookup/put/get_or_call, TTL, LRU, stats, SQLite, snapshots
  snapshot.py     snapshot format, strict validation, import result types
  calibration.py  labelled-pair threshold sweep (precision/recall/F1)
  fake_llm.py     deterministic offline fake LLM (invented demo pricing)
  api.py          FastAPI: /health, /v1/complete, /v1/stats, DELETE namespace
  cli.py          scripted demo
tests/            embeddings, cache behaviour, API, CLI, snapshots, calibration (49 tests)
```

## Snapshots: portable JSON export/import

SQLite keeps the cache alive on one machine; a snapshot moves it. Export
writes live entries only (expired ones are purged first), sorted so
snapshots diff cleanly, with a `format`/`version`/`dimension` header:

```python
from semantic_cache import SemanticCache, SnapshotError

cache.save_snapshot("warm-cache.json")            # all namespaces
cache.save_snapshot("support.json", namespace="support")

other = SemanticCache("other.db")
result = other.load_snapshot("warm-cache.json")   # merge: existing ids skipped
print(result.imported, result.skipped_expired, result.skipped_duplicates)
other.load_snapshot("warm-cache.json", replace=True)  # clear + restore counters
```

Import validates the whole document before touching the cache — wrong
version, dimension mismatch, malformed entries, or duplicate ids raise
`SnapshotError` and change nothing. Expired entries are skipped by default
(`skip_expired=False` imports them, after which normal TTL purging applies).
Merge mode leaves counters untouched; `replace=True` clears each namespace
present in the snapshot and restores its counters. `snapshot_dict()` /
`restore_snapshot(data)` expose the same flow without a file.

## Threshold calibration: pick the cut-off from labelled pairs

The default threshold (0.72) is tuned on the demo set; your prompts will
differ. Label a small set of prompt pairs -- paraphrases that *should*
reuse an answer and different questions that *should not* -- and sweep:

```python
from semantic_cache import calibrate_threshold

pairs = [
    ("How do I reset my password?", "password reset steps", True),
    ("What is your refund policy?", "refund policy details", True),
    ("capital of France", "capital of Japan", False),   # similar words, different answer
    ("reset my password", "refund policy", False),
]
report = calibrate_threshold(pairs)          # thresholds 0.05..1.00
print(report.recommended_threshold)          # 0.75
print(report.recommended.precision, report.recommended.recall)  # 1.0 1.0
print(report.to_csv())                       # full sweep: TP/FP/FN/TN + scores
```

A pair counts as a predicted hit when its similarity is at or above the
threshold -- the same rule `lookup()` uses. The recommendation maximises
F1, breaking ties toward higher precision (a false hit serves a wrong
answer; a miss only costs a call) and then toward the higher threshold.
`cache.calibrate_threshold(pairs, apply=True)` runs the sweep with the
cache's own embedder and adopts the recommendation as its
`default_threshold`. Calibration is offline: it embeds only the pairs
you pass and never calls an LLM. The pairs above are illustrative
sample data -- calibrate on pairs drawn from your own prompt traffic,
and expect the hashing embedder's lexical limits (see Limitations) to
show up as pairs no threshold can separate.

## Limitations

- Hashing embeddings capture **lexical overlap**, not learned semantics:
  paraphrases with no shared vocabulary ("forgot my login" vs "reset
  password") will miss. A real deployment would plug in a sentence-embedding
  model behind the same interface.
- Threshold choice is a precision/recall trade-off: too low returns answers
  to different questions ("capital of France" vs "capital of Japan" score
  ~0.42 here, safely below the 0.72 default); too high wastes hits. Tune it
  on your own prompt traffic.
- Linear-scan lookup is O(entries) per namespace — fine for hundreds to a
  few thousand entries, not for millions.
- Single-process SQLite store; no cross-instance coherence, no auth on the
  demo API, and cached answers can go stale within their TTL by design.
- Saved-cost figures are demo estimates from invented pricing, and token
  counts are word-based approximations.

## License

MIT — see [LICENSE](LICENSE).
