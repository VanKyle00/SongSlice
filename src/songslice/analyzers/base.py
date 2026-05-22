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

    def __post_init__(self) -> None:
        if not self.min_section_seconds > 0:
            raise ValueError("min_section_seconds must be greater than 0")
        if not self.max_sections >= 1:
            raise ValueError("max_sections must be at least 1")
        if not self.hop_length > 0:
            raise ValueError("hop_length must be greater than 0")
        if not 0 <= self.novelty_percentile <= 100:
            raise ValueError("novelty_percentile must be between 0 and 100")
        if not 0 <= self.similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be between 0 and 1")


class Analyzer(Protocol):
    name: str

    def analyze(self, audio: np.ndarray, sr: int, source_file: str) -> SectionTimeline:
        ...
