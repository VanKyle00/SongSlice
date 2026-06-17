from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from songslice.models import SectionTimeline


@dataclass(frozen=True)
class AnalyzerConfig:
    min_section_seconds: float = 8.0
    max_sections: int = 16
    hop_length: int = 512
    use_beat_sync: bool = True
    checkerboard_half_beats: int = 16
    boundary_snap_beats: int = 2
    max_groups: int = 8
    harmonic_similarity_threshold: float = 0.5
    timbral_similarity_threshold: float = 0.5
    n_label_groups: int | None = None

    def __post_init__(self) -> None:
        if not self.min_section_seconds > 0:
            raise ValueError("min_section_seconds must be greater than 0")
        if not self.max_sections >= 1:
            raise ValueError("max_sections must be at least 1")
        if not self.hop_length > 0:
            raise ValueError("hop_length must be greater than 0")
        if not self.checkerboard_half_beats >= 1:
            raise ValueError("checkerboard_half_beats must be at least 1")
        if self.boundary_snap_beats < 0:
            raise ValueError("boundary_snap_beats must be non-negative")
        if not self.max_groups >= 2:
            raise ValueError("max_groups must be at least 2")
        if not 0.0 < self.harmonic_similarity_threshold <= 1.0:
            raise ValueError("harmonic_similarity_threshold must be in (0, 1]")
        if not 0.0 < self.timbral_similarity_threshold <= 1.0:
            raise ValueError("timbral_similarity_threshold must be in (0, 1]")
        if self.n_label_groups is not None and self.n_label_groups < 1:
            raise ValueError("n_label_groups must be at least 1")


class Analyzer(Protocol):
    name: str
    supports_beat_sync: bool

    def analyze(self, audio: np.ndarray, sr: int, source_file: str) -> SectionTimeline:
        ...

    def describe(self) -> dict[str, Any]:
        ...
