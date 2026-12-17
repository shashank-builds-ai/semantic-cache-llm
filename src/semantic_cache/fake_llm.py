"""A deterministic fake LLM for offline demos and tests.

It never calls a network. Answers are templated from prompt keywords so the
demo is reproducible. Token counts are rough word-based estimates and the
price is an invented demo figure, labelled as such everywhere it surfaces.
"""

from __future__ import annotations

from dataclasses import dataclass

# Invented demo pricing (USD per 1,000 tokens). NOT a real provider price.
DEMO_PRICE_PER_1K_TOKENS_USD = 0.002


@dataclass(frozen=True)
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    model: str = "fake-llm-demo"


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text.split()) * 1.3))


class FakeLLM:
    """Keyword-templated stand-in for a chat model."""

    _ANSWERS = (
        (("capital", "france"), "The capital of France is Paris."),
        (("capital", "japan"), "The capital of Japan is Tokyo."),
        (("reset", "password"), "Open Settings > Security > Reset password, then follow the email link."),
        (("refund",), "Refunds are issued to the original payment method within 5-10 business days."),
        (("shipping",), "Standard shipping takes 3-5 business days; express takes 1-2."),
        (("hours",), "Support is available Monday to Friday, 9am-6pm Eastern."),
    )

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, prompt: str) -> LLMResult:
        self.calls += 1
        lowered = prompt.lower()
        text = "Here is a deterministic demo answer to your question."
        for keywords, answer in self._ANSWERS:
            if all(k in lowered for k in keywords):
                text = answer
                break
        prompt_tokens = estimate_tokens(prompt)
        completion_tokens = estimate_tokens(text)
        cost = (prompt_tokens + completion_tokens) / 1000 * DEMO_PRICE_PER_1K_TOKENS_USD
        return LLMResult(text, prompt_tokens, completion_tokens, round(cost, 6))
