from __future__ import annotations

from pathlib import Path
from typing import Iterable, Literal

from songslice.models import Section, SectionTimeline


AnnotationFormat = Literal["salami", "isophonics"]


def _remap_to_letters(raw_labels: Iterable[str]) -> list[str]:
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    mapping: dict[str, str] = {}
    output: list[str] = []
    for raw in raw_labels:
        key = raw.strip().lower()
        if key not in mapping:
            if len(mapping) < len(alphabet):
                mapping[key] = alphabet[len(mapping)]
            else:
                mapping[key] = f"Z{len(mapping) - len(alphabet) + 1}"
        output.append(mapping[key])
    return output


def _build_timeline(
    source_file: str,
    starts: list[float],
    ends: list[float],
    raw_labels: list[str],
) -> SectionTimeline:
    if not raw_labels:
        raise ValueError("annotation file contains no sections")
    letters = _remap_to_letters(raw_labels)
    sections = [
        Section(
            index=index,
            label=label,
            start_seconds=start,
            end_seconds=end,
            boundary_confidence=1.0,
            group_confidence=1.0,
        )
        for index, (label, start, end) in enumerate(zip(letters, starts, ends), start=1)
    ]
    duration = ends[-1] if ends else 0.0
    return SectionTimeline(
        source_file=source_file,
        duration_seconds=duration,
        overall_confidence=1.0,
        sections=sections,
    )


def load_salami(path: str | Path) -> SectionTimeline:
    source = Path(path)
    lines = [line.strip() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    starts: list[float] = []
    raw_labels: list[str] = []
    for line_number, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"malformed line {line_number} in {source.name}: {line!r}")
        try:
            start = float(parts[0])
        except ValueError as exc:
            raise ValueError(f"malformed line {line_number} in {source.name}: {line!r}") from exc
        label = " ".join(parts[1:])
        starts.append(start)
        raw_labels.append(label)

    if len(starts) < 2:
        raise ValueError(
            f"{source.name} must contain at least two lines "
            "(boundary points plus a trailing end-of-track marker)"
        )

    # Sections are (start[i], start[i+1], label[i]) for i in [0, len-1).
    # SALAMI's last line is treated as the end-of-track marker (its label is dropped).
    section_starts = starts[:-1]
    section_ends = starts[1:]
    section_labels = raw_labels[:-1]

    return _build_timeline(source.name, section_starts, section_ends, section_labels)


def load_isophonics(path: str | Path) -> SectionTimeline:
    source = Path(path)
    lines = [line.strip() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    starts: list[float] = []
    ends: list[float] = []
    raw_labels: list[str] = []
    for line_number, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) < 3:
            raise ValueError(f"malformed line {line_number} in {source.name}: {line!r}")
        try:
            start = float(parts[0])
            end = float(parts[1])
        except ValueError as exc:
            raise ValueError(f"malformed line {line_number} in {source.name}: {line!r}") from exc
        starts.append(start)
        ends.append(end)
        raw_labels.append(" ".join(parts[2:]))

    return _build_timeline(source.name, starts, ends, raw_labels)


def load(path: str | Path, format: AnnotationFormat) -> SectionTimeline:
    if format == "salami":
        return load_salami(path)
    if format == "isophonics":
        return load_isophonics(path)
    raise ValueError(f"unknown annotation format: {format!r}")
