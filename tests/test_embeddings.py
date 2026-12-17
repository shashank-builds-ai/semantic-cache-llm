import math

import pytest

from semantic_cache.embeddings import HashingEmbedder, cosine_similarity, tokenize


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("What is the Capital of France?") == ["capital", "france"]


def test_tokenize_keeps_numbers():
    assert tokenize("order 42 status") == ["order", "42", "status"]


def test_embed_dimension_and_norm():
    vector = HashingEmbedder(128).embed("reset my password please")
    assert len(vector) == 128
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, abs_tol=1e-9)


def test_embed_is_deterministic():
    embedder = HashingEmbedder()
    assert embedder.embed("refund policy") == embedder.embed("refund policy")


def test_embed_empty_text_is_zero_vector():
    assert HashingEmbedder(32).embed("the a an") == [0.0] * 32


def test_embed_rejects_tiny_dimension():
    with pytest.raises(ValueError):
        HashingEmbedder(4)


def test_cosine_identical_is_one():
    embedder = HashingEmbedder()
    v = embedder.embed("shipping times")
    assert cosine_similarity(v, v) == pytest.approx(1.0)


def test_paraphrase_beats_unrelated():
    embedder = HashingEmbedder()
    base = embedder.embed("how do i reset my password")
    paraphrase = embedder.embed("password reset steps")
    unrelated = embedder.embed("capital of japan")
    assert cosine_similarity(base, paraphrase) > cosine_similarity(base, unrelated)


def test_cosine_dimension_mismatch_raises():
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 0.0])
