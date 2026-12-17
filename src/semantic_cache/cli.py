"""Offline CLI demo: paraphrases hit, new topics miss, namespaces isolate."""

from __future__ import annotations

from .cache import SemanticCache
from .fake_llm import FakeLLM

SCRIPT = [
    ("support", "How do I reset my password?"),
    ("support", "password reset steps please"),          # paraphrase -> hit
    ("support", "What is your refund policy?"),
    ("support", "refund policy details"),                # paraphrase -> hit
    ("support", "What are your support hours?"),         # new topic -> miss
    ("trivia", "What is the capital of France?"),
    ("trivia", "capital of France?"),                    # paraphrase -> hit
    ("support", "What is the capital of France?"),       # other namespace -> miss
]


def main() -> None:
    cache = SemanticCache()
    llm = FakeLLM()
    print("Semantic cache demo (fake LLM, invented demo pricing)\n")
    for namespace, prompt in SCRIPT:
        result = cache.get_or_call(prompt, llm.complete, namespace=namespace)
        tag = "HIT " if result.cached else "MISS"
        sim = f" sim={result.similarity:.3f}" if result.similarity is not None else ""
        print(f"[{tag}] ({namespace}) {prompt!r}{sim}")
        print(f"       -> {result.text}")
    print(f"\nLLM calls made: {llm.calls} of {len(SCRIPT)} prompts")
    for namespace in ("support", "trivia"):
        s = cache.stats(namespace)
        print(
            f"{namespace}: entries={s.entries} hits={s.hits} misses={s.misses} "
            f"hit_rate={s.hit_rate:.0%} "
            f"estimated_saved=${s.saved_cost_usd:.6f} (demo pricing) "
            f"saved_tokens={s.saved_tokens}"
        )


if __name__ == "__main__":
    main()
