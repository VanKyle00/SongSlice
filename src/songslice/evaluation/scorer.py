from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import mir_eval
import numpy as np

from songslice.models import SectionTimeline


@dataclass(frozen=True)
class BenchScore:
    boundary_f_05: float
    boundary_p_05: float
    boundary_r_05: float
    boundary_f_3: float
    boundary_p_3: float
    boundary_r_3: float
    pairwise_f: float
    pairwise_p: float
    pairwise_r: float


@dataclass(frozen=True)
class CorpusScore:
    track_count: int
    boundary_f_05: float
    boundary_f_3: float
    pairwise_f: float


def _intervals_and_labels(timeline: SectionTimeline) -> tuple[np.ndarray, list[str]]:
    intervals = np.array(
        [[section.start_seconds, section.end_seconds] for section in timeline.sections],
        dtype=float,
    )
    labels = [section.label for section in timeline.sections]
    return intervals, labels


def score(reference: SectionTimeline, predicted: SectionTimeline) -> BenchScore:
    ref_intervals, ref_labels = _intervals_and_labels(reference)
    est_intervals, est_labels = _intervals_and_labels(predicted)

    precision_05, recall_05, f_05 = mir_eval.segment.detection(
        ref_intervals, est_intervals, window=0.5, trim=True
    )
    precision_3, recall_3, f_3 = mir_eval.segment.detection(
        ref_intervals, est_intervals, window=3.0, trim=True
    )
    pairwise_p, pairwise_r, pairwise_f = mir_eval.segment.pairwise(
        ref_intervals, ref_labels, est_intervals, est_labels
    )

    return BenchScore(
        boundary_f_05=float(f_05),
        boundary_p_05=float(precision_05),
        boundary_r_05=float(recall_05),
        boundary_f_3=float(f_3),
        boundary_p_3=float(precision_3),
        boundary_r_3=float(recall_3),
        pairwise_f=float(pairwise_f),
        pairwise_p=float(pairwise_p),
        pairwise_r=float(pairwise_r),
    )


def score_corpus(scores: Iterable[BenchScore]) -> CorpusScore:
    materialized = list(scores)
    if not materialized:
        return CorpusScore(track_count=0, boundary_f_05=0.0, boundary_f_3=0.0, pairwise_f=0.0)
    n = len(materialized)
    return CorpusScore(
        track_count=n,
        boundary_f_05=sum(s.boundary_f_05 for s in materialized) / n,
        boundary_f_3=sum(s.boundary_f_3 for s in materialized) / n,
        pairwise_f=sum(s.pairwise_f for s in materialized) / n,
    )
