"""Threshold calibration: sweep, recommendation, export, validation."""

import pytest

from semantic_cache import (
    CalibrationPair,
    SemanticCache,
    calibrate_threshold,
)

# Similarities with the default embedder (measured): positives score
# 0.776 / 0.811 / 1.000, negatives 0.479 / 0.0 / 0.0 -- cleanly separable.
SEPARABLE = [
    ("How do I reset my password?", "password reset steps", True),
    ("What is your refund policy?", "refund policy details", True),
    ("capital of France", "capital of France?", True),
    ("capital of France", "capital of Japan", False),
    ("reset my password", "refund policy", False),
    ("support hours", "capital of France", False),
]


def test_perfectly_separable_pairs_recommend_highest_perfect_threshold():
    report = calibrate_threshold(SEPARABLE)
    assert report.pair_count == 6
    assert report.positive_count == 3
    assert report.negative_count == 3
    # Every threshold in (0.479, 0.776] is perfect; the tie-break picks
    # the highest grid point that still is: 0.75 on the 0.05 grid.
    assert report.recommended_threshold == pytest.approx(0.75)
    best = report.recommended
    assert (best.true_positives, best.false_positives) == (3, 0)
    assert (best.false_negatives, best.true_negatives) == (0, 3)
    assert best.precision == 1.0
    assert best.recall == 1.0
    assert best.f1 == 1.0


def test_confusion_matrix_and_scores_at_explicit_thresholds():
    report = calibrate_threshold(SEPARABLE, thresholds=[0.4, 0.9])
    low, high = report.points
    # 0.4 admits the France/Japan false hit (similarity ~0.479).
    assert (low.true_positives, low.false_positives) == (3, 1)
    assert (low.false_negatives, low.true_negatives) == (0, 2)
    assert low.precision == pytest.approx(0.75)
    assert low.recall == 1.0
    assert low.f1 == pytest.approx(2 * 0.75 / 1.75)
    # 0.9 keeps only the identical pair: perfect precision, poor recall.
    assert (high.true_positives, high.false_positives) == (1, 0)
    assert high.precision == 1.0
    assert high.recall == pytest.approx(1 / 3)
    # F1 favours the low threshold here despite the false hit.
    assert report.recommended_threshold == pytest.approx(0.4)


def test_accepts_calibration_pair_objects_and_dedupes_thresholds():
    pairs = [CalibrationPair(a, b, hit) for a, b, hit in SEPARABLE]
    report = calibrate_threshold(pairs, thresholds=[0.72, 0.5, 0.72])
    assert [point.threshold for point in report.points] == [0.5, 0.72]


def test_report_exports_dict_and_csv():
    report = calibrate_threshold(SEPARABLE, thresholds=[0.5, 0.75])
    data = report.to_dict()
    assert data["recommended_threshold"] == pytest.approx(0.75)
    assert data["pair_count"] == 6
    assert len(data["points"]) == 2
    assert data["points"][0]["f1"] == 1.0

    lines = report.to_csv().strip().splitlines()
    assert lines[0] == (
        "threshold,true_positives,false_positives,false_negatives,"
        "true_negatives,precision,recall,f1"
    )
    assert lines[1] == "0.5000,3,0,0,3,1.0000,1.0000,1.0000"
    assert lines[2] == "0.7500,3,0,0,3,1.0000,1.0000,1.0000"


def test_single_class_pairs_still_sweep():
    only_positive = [pair for pair in SEPARABLE if pair[2]]
    report = calibrate_threshold(only_positive, thresholds=[0.5, 0.95])
    assert report.negative_count == 0
    assert report.recommended_threshold == pytest.approx(0.5)
    assert report.recommended.recall == 1.0

    only_negative = [pair for pair in SEPARABLE if not pair[2]]
    report = calibrate_threshold(only_negative, thresholds=[0.4, 0.5])
    # No positives: recall/F1 are 0 everywhere, so the tie-break
    # (precision, then higher threshold) selects the safer 0.5, which
    # also has no false positives.
    assert report.recommended_threshold == pytest.approx(0.5)
    assert report.recommended.false_positives == 0
    assert report.recommended.f1 == 0.0


def test_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError, match="must not be empty"):
        calibrate_threshold([])
    with pytest.raises(ValueError, match="non-empty string"):
        calibrate_threshold([("", "refund policy", True)])
    with pytest.raises(ValueError, match="should_hit must be a bool"):
        calibrate_threshold([("refund policy", "refund details", "yes")])
    with pytest.raises(ValueError, match="must be a CalibrationPair"):
        calibrate_threshold([("only", "two")])
    with pytest.raises(ValueError, match="must not be empty"):
        calibrate_threshold(SEPARABLE, thresholds=[])
    for bad in (0.0, -0.1, 1.01, "high", True):
        with pytest.raises(ValueError):
            calibrate_threshold(SEPARABLE, thresholds=[bad])


def test_cache_method_uses_its_embedder_and_apply_is_opt_in():
    cache = SemanticCache(":memory:")
    try:
        assert cache.default_threshold == pytest.approx(0.72)
        report = cache.calibrate_threshold(SEPARABLE)
        assert report.recommended_threshold == pytest.approx(0.75)
        # Without apply=True the live threshold is untouched.
        assert cache.default_threshold == pytest.approx(0.72)

        cache.calibrate_threshold(SEPARABLE, apply=True)
        assert cache.default_threshold == pytest.approx(0.75)
    finally:
        cache.close()


def test_applied_threshold_changes_lookup_behaviour():
    cache = SemanticCache(":memory:", default_threshold=0.99)
    try:
        from semantic_cache import LLMResult

        cache.put(
            "How do I reset my password?",
            LLMResult(text="Use Settings > Security.", prompt_tokens=6,
                      completion_tokens=4, cost_usd=0.0),
        )
        # Paraphrase similarity is ~0.776: a miss at 0.99...
        assert cache.lookup("password reset steps") is None
        # ...and a hit once calibration applies its 0.75 recommendation.
        cache.calibrate_threshold(SEPARABLE, apply=True)
        hit = cache.lookup("password reset steps")
        assert hit is not None
        assert hit.response == "Use Settings > Security."
    finally:
        cache.close()
