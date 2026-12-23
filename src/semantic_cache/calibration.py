"""Threshold calibration from labelled prompt pairs.

The cache threshold is a precision/recall trade-off: too low and a
*different* question reuses a cached answer (a false hit, the expensive
mistake), too high and genuine paraphrases miss and pay for a new LLM
call. This module measures that trade-off on labelled pairs --
``(prompt_a, prompt_b, should_hit)`` -- by sweeping candidate
thresholds over the pair similarities and reporting the confusion
matrix, precision, recall, and F1 at each one, plus a recommendation.

The recommendation maximises F1; ties break toward higher precision
(false hits are worse than misses here) and then toward the higher
threshold. Calibration is offline and deterministic: it only embeds
the supplied prompts, it never touches a live cache or an LLM.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .embeddings import HashingEmbedder, cosine_similarity

@dataclass(frozen=True)
class CalibrationPair:
    """Two prompts and whether the second should reuse the first's answer."""

    prompt_a: str
    prompt_b: str
    should_hit: bool


@dataclass(frozen=True)
class ThresholdPoint:
    """Confusion matrix and scores for one candidate threshold."""

    threshold: float
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int

    @property
    def precision(self) -> float:
        predicted = self.true_positives + self.false_positives
        return self.true_positives / predicted if predicted else 0.0

    @property
    def recall(self) -> float:
        actual = self.true_positives + self.false_negatives
        return self.true_positives / actual if actual else 0.0

    @property
    def f1(self) -> float:
        precision, recall = self.precision, self.recall
        if precision + recall == 0.0:
            return 0.0
        return 2.0 * precision * recall / (precision + recall)

    def to_dict(self) -> dict:
        return {
            "threshold": self.threshold,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "true_negatives": self.true_negatives,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Full sweep result: one point per threshold plus the recommendation."""

    points: tuple[ThresholdPoint, ...]
    recommended_threshold: float
    pair_count: int
    positive_count: int
    negative_count: int

    @property
    def recommended(self) -> ThresholdPoint:
        """The sweep point at the recommended threshold."""
        for point in self.points:
            if point.threshold == self.recommended_threshold:
                return point
        raise AssertionError("recommended threshold is not in the sweep")

    def to_dict(self) -> dict:
        return {
            "pair_count": self.pair_count,
            "positive_count": self.positive_count,
            "negative_count": self.negative_count,
            "recommended_threshold": self.recommended_threshold,
            "points": [point.to_dict() for point in self.points],
        }

    def to_csv(self) -> str:
        """The sweep as CSV text (header + one row per threshold)."""
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(
            [
                "threshold",
                "true_positives",
                "false_positives",
                "false_negatives",
                "true_negatives",
                "precision",
                "recall",
                "f1",
            ]
        )
        for point in self.points:
            writer.writerow(
                [
                    f"{point.threshold:.4f}",
                    point.true_positives,
                    point.false_positives,
                    point.false_negatives,
                    point.true_negatives,
                    f"{point.precision:.4f}",
                    f"{point.recall:.4f}",
                    f"{point.f1:.4f}",
                ]
            )
        return buffer.getvalue()


def _coerce_pair(raw: object, index: int) -> CalibrationPair:
    if isinstance(raw, CalibrationPair):
        pair = raw
    elif isinstance(raw, (tuple, list)) and len(raw) == 3:
        pair = CalibrationPair(raw[0], raw[1], raw[2])
    else:
        raise ValueError(
            f"pair {index} must be a CalibrationPair or "
            "(prompt_a, prompt_b, should_hit) tuple"
        )
    for label, prompt in (("prompt_a", pair.prompt_a), ("prompt_b", pair.prompt_b)):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"pair {index}: {label} must be a non-empty string")
    if not isinstance(pair.should_hit, bool):
        raise ValueError(f"pair {index}: should_hit must be a bool")
    return pair


def _coerce_thresholds(thresholds: Sequence[float] | None) -> list[float]:
    if thresholds is None:
        # 0.05, 0.10, ..., 1.00 -- the same range SemanticCache accepts.
        return [round(0.05 * step, 10) for step in range(1, 21)]
    cleaned: set[float] = set()
    for value in thresholds:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"threshold {value!r} is not a number")
        threshold = float(value)
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold {value!r} must be in (0, 1]")
        cleaned.add(threshold)
    if not cleaned:
        raise ValueError("thresholds must not be empty")
    return sorted(cleaned)


def calibrate_threshold(
    pairs: Iterable[CalibrationPair | tuple[str, str, bool]],
    embedder: HashingEmbedder | None = None,
    thresholds: Sequence[float] | None = None,
) -> CalibrationReport:
    """Sweep thresholds over labelled pairs and recommend one.

    A pair is predicted to hit when its cosine similarity is at or
    above the threshold (the same rule :meth:`SemanticCache.lookup`
    uses). The recommended threshold maximises F1, breaking ties
    toward higher precision, then toward the higher threshold.

    Raises ``ValueError`` for an empty pair set, malformed pairs, or
    thresholds outside ``(0, 1]``.
    """
    coerced = [_coerce_pair(raw, index) for index, raw in enumerate(pairs)]
    if not coerced:
        raise ValueError("pairs must not be empty")
    candidates = _coerce_thresholds(thresholds)
    embedder = embedder or HashingEmbedder()

    scored: list[tuple[float, bool]] = []
    for pair in coerced:
        similarity = cosine_similarity(
            embedder.embed(pair.prompt_a), embedder.embed(pair.prompt_b)
        )
        # Guard against float dust pushing a self-similarity past 1.0.
        scored.append((max(-1.0, min(1.0, similarity)), pair.should_hit))

    points: list[ThresholdPoint] = []
    for threshold in candidates:
        tp = fp = fn = tn = 0
        for similarity, should_hit in scored:
            predicted_hit = similarity >= threshold
            if predicted_hit and should_hit:
                tp += 1
            elif predicted_hit:
                fp += 1
            elif should_hit:
                fn += 1
            else:
                tn += 1
        points.append(ThresholdPoint(threshold, tp, fp, fn, tn))

    best = max(points, key=lambda p: (p.f1, p.precision, p.threshold))
    positives = sum(1 for pair in coerced if pair.should_hit)
    return CalibrationReport(
        points=tuple(points),
        recommended_threshold=best.threshold,
        pair_count=len(coerced),
        positive_count=positives,
        negative_count=len(coerced) - positives,
    )
