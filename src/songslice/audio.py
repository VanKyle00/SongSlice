from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from songslice.models import Section, SectionTimeline


SliceRange = tuple[Section, int, int, str]


def load_audio(path: str | Path, target_sr: int = 22050) -> tuple[np.ndarray, int]:
    audio, sr = librosa.load(Path(path), sr=target_sr, mono=True)
    return audio.astype(np.float32), int(sr)


def _format_seconds(seconds: float) -> str:
    rounded = int(round(seconds))
    minutes, remaining_seconds = divmod(rounded, 60)
    return f"{minutes}m{remaining_seconds:02d}s"


def build_slice_filename(index: int, label: str, start_seconds: float, end_seconds: float) -> str:
    safe_label = "".join(char for char in label if char.isalnum()) or "X"
    return (
        f"{index:02d}_{safe_label}_"
        f"{_format_seconds(start_seconds)}-{_format_seconds(end_seconds)}.wav"
    )


def export_slices(
    audio: np.ndarray,
    sr: int,
    timeline: SectionTimeline,
    output_dir: str | Path,
) -> SectionTimeline:
    timeline.validate()

    slice_ranges: list[SliceRange] = []
    for section in timeline.sections:
        start_sample = int(round(section.start_seconds * sr))
        end_sample = int(round(section.end_seconds * sr))
        filename = build_slice_filename(
            section.index,
            section.label,
            section.start_seconds,
            section.end_seconds,
        )
        if not 0 <= start_sample < end_sample <= len(audio):
            raise ValueError(
                "section range outside audio bounds: "
                f"{section.index} {section.label} "
                f"({start_sample}:{end_sample}, audio length {len(audio)})"
            )
        slice_ranges.append((section, start_sample, end_sample, filename))

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    exported_sections: list[Section] = []
    for section, start_sample, end_sample, filename in slice_ranges:
        slice_audio = audio[start_sample:end_sample]
        sf.write(output_path / filename, slice_audio, sr)
        exported_sections.append(replace(section, slice_file=filename))

    updated = timeline.with_sections(exported_sections)
    updated.validate()
    return updated
