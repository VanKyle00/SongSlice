from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Any, Sequence


class TimelineValidationError(ValueError):
    """Raised when a section timeline is internally inconsistent."""


def _require_confidence(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise TimelineValidationError(f"{name} must be between 0.0 and 1.0")


def _require_finite_seconds(name: str, value: float) -> None:
    if not isfinite(value):
        raise TimelineValidationError(f"{name} must be finite")


@dataclass(frozen=True)
class Section:
    index: int
    label: str
    start_seconds: float
    end_seconds: float
    boundary_confidence: float
    group_confidence: float
    slice_file: str | None = None
    snapped_to_beat: bool | None = None

    @property
    def duration_seconds(self) -> float:
        return round(self.end_seconds - self.start_seconds, 6)

    def with_slice_file(self, slice_file: str) -> "Section":
        return replace(self, slice_file=slice_file)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "index": self.index,
            "label": self.label,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "duration_seconds": self.duration_seconds,
            "boundary_confidence": self.boundary_confidence,
            "group_confidence": self.group_confidence,
            "slice_file": self.slice_file,
        }
        if self.snapped_to_beat is not None:
            payload["snapped_to_beat"] = self.snapped_to_beat
        return payload


@dataclass(frozen=True)
class SectionTimeline:
    source_file: str
    duration_seconds: float
    overall_confidence: float
    sections: Sequence[Section] = field(default_factory=tuple)
    estimated_tempo_bpm: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "sections", tuple(self.sections))

    @property
    def structure(self) -> str:
        return " ".join(section.label for section in self.sections)

    def validate(self, tolerance_seconds: float = 0.05) -> None:
        _require_finite_seconds("duration_seconds", self.duration_seconds)
        _require_finite_seconds("tolerance_seconds", tolerance_seconds)
        if self.duration_seconds <= 0:
            raise TimelineValidationError("duration_seconds must be positive")
        _require_confidence("overall_confidence", self.overall_confidence)
        if not self.sections:
            raise TimelineValidationError("timeline must contain at least one section")

        previous_end = 0.0
        for expected_index, section in enumerate(self.sections, start=1):
            if section.index != expected_index:
                raise TimelineValidationError("section indexes must be sequential")
            if not section.label:
                raise TimelineValidationError("section labels must be non-empty")
            _require_finite_seconds("start_seconds", section.start_seconds)
            _require_finite_seconds("end_seconds", section.end_seconds)
            if section.start_seconds < 0:
                raise TimelineValidationError("section starts before track start")
            if section.end_seconds > self.duration_seconds:
                raise TimelineValidationError("section ends after track duration")
            if section.end_seconds <= section.start_seconds:
                raise TimelineValidationError("section duration must be positive")
            _require_confidence("boundary_confidence", section.boundary_confidence)
            _require_confidence("group_confidence", section.group_confidence)

            delta = section.start_seconds - previous_end
            if delta > tolerance_seconds:
                raise TimelineValidationError("timeline contains a gap")
            if delta < -tolerance_seconds:
                raise TimelineValidationError("timeline sections overlap")
            previous_end = section.end_seconds

        if abs(previous_end - self.duration_seconds) > tolerance_seconds:
            raise TimelineValidationError("timeline does not cover full track")

    def with_sections(self, sections: Sequence[Section]) -> "SectionTimeline":
        return replace(self, sections=sections)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "source_file": self.source_file,
            "duration_seconds": self.duration_seconds,
            "overall_confidence": self.overall_confidence,
            "structure": self.structure,
            "sections": [section.to_dict() for section in self.sections],
        }
        if self.estimated_tempo_bpm is not None:
            payload["estimated_tempo_bpm"] = self.estimated_tempo_bpm
        return payload
