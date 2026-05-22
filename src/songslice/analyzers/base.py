from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from songslice.models import SectionTimeline


@dataclass(frozen=True)
class AnalyzerConfig:
    min_section_seconds: float = 8.0
    max_sections: int = 16
    hop_length: int = 512
    novelty_percentile: float = 75.0
    similarity_threshold: float = 0.9


class Analyzer(Protocol):
    name: str

    def analyze(self, audio: np.ndarray, sr: int, source_file: str) -> SectionTimeline:
        ...
