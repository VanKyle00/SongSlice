from __future__ import annotations

import numpy as np

from songslice.evaluation.scorer import BenchScore, CorpusScore, score, score_corpus
from songslice.models import Section, SectionTimeline


def _timeline(sections: list[tuple[int, str, float, float]], duration: float) -> SectionTimeline:
    built = [
        Section(index, label, start, end, 1.0, 1.0)
        for index, label, start, end in sections
    ]
    return SectionTimeline(
        source_file="t.wav",
        duration_seconds=duration,
        overall_confidence=1.0,
        sections=built,
    )


def test_identical_timelines_score_perfectly():
    timeline = _timeline(
        [(1, "A", 0.0, 4.0), (2, "B", 4.0, 8.0), (3, "A", 8.0, 12.0)],
        duration=12.0,
    )

    result = score(timeline, timeline)

    assert isinstance(result, BenchScore)
    assert result.boundary_f_05 == 1.0
    assert result.boundary_f_3 == 1.0
    assert result.pairwise_f == 1.0


def test_small_shift_keeps_3s_window_high_drops_0_5s_window():
    reference = _timeline(
        [(1, "A", 0.0, 4.0), (2, "B", 4.0, 8.0), (3, "A", 8.0, 12.0)],
        duration=12.0,
    )
    shifted = _timeline(
        [(1, "A", 0.0, 4.6), (2, "B", 4.6, 8.6), (3, "A", 8.6, 12.0)],
        duration=12.0,
    )

    result = score(reference, shifted)

    assert result.boundary_f_3 >= 0.9
    assert result.boundary_f_05 < 0.9


def test_random_predictions_score_low():
    rng = np.random.default_rng(0)
    reference = _timeline(
        [(1, "A", 0.0, 4.0), (2, "B", 4.0, 8.0), (3, "A", 8.0, 12.0)],
        duration=12.0,
    )
    random_boundaries = sorted(rng.uniform(0.0, 12.0, size=2).tolist())
    predicted = _timeline(
        [
            (1, "X", 0.0, random_boundaries[0]),
            (2, "Y", random_boundaries[0], random_boundaries[1]),
            (3, "Z", random_boundaries[1], 12.0),
        ],
        duration=12.0,
    )

    result = score(reference, predicted)

    assert result.boundary_f_05 <= 0.5


def test_score_corpus_means_each_field():
    a = BenchScore(0.5, 0.5, 0.5, 0.7, 0.7, 0.7, 0.6, 0.6, 0.6)
    b = BenchScore(0.7, 0.7, 0.7, 0.9, 0.9, 0.9, 0.8, 0.8, 0.8)

    corpus = score_corpus([a, b])

    assert isinstance(corpus, CorpusScore)
    assert corpus.track_count == 2
    assert corpus.boundary_f_05 == 0.6
    assert corpus.boundary_f_3 == 0.8
    assert corpus.pairwise_f == 0.7


def test_score_corpus_handles_empty_iterable():
    corpus = score_corpus([])
    assert corpus.track_count == 0
    assert corpus.boundary_f_05 == 0.0
    assert corpus.boundary_f_3 == 0.0
    assert corpus.pairwise_f == 0.0
