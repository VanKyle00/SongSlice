from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from songslice.analyzers.base import AnalyzerConfig
from songslice.analyzers.hybrid_local import HybridLocalAnalyzer
from songslice.audio import export_slices, load_audio
from songslice.models import SectionTimeline


@dataclass(frozen=True)
class AnalysisResult:
    timeline: SectionTimeline
    output_dir: Path
    timeline_path: Path
    csv_path: Path


def write_metadata(timeline: SectionTimeline, output_dir: str | Path) -> tuple[Path, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    timeline_path = output_path / "sections.json"
    csv_path = output_path / "sections.csv"

    timeline_path.write_text(
        json.dumps(timeline.to_dict(), indent=2),
        encoding="utf-8",
    )

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "index",
                "label",
                "start_seconds",
                "end_seconds",
                "duration_seconds",
                "boundary_confidence",
                "group_confidence",
                "slice_file",
                "snapped_to_beat",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        for section in timeline.sections:
            writer.writerow(section.to_dict())

    return timeline_path, csv_path


def analyze_file(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    target_sr: int = 22050,
    min_section_seconds: float = 8.0,
    max_sections: int = 16,
    harmonic_similarity_threshold: float = 0.5,
    timbral_similarity_threshold: float = 0.5,
) -> AnalysisResult:
    source_path = Path(input_path)
    output_path = Path(output_dir)
    audio, sr = load_audio(source_path, target_sr=target_sr)
    analyzer = HybridLocalAnalyzer(
        AnalyzerConfig(
            min_section_seconds=min_section_seconds,
            max_sections=max_sections,
            harmonic_similarity_threshold=harmonic_similarity_threshold,
            timbral_similarity_threshold=timbral_similarity_threshold,
        )
    )
    timeline = analyzer.analyze(audio, sr, source_path.name)
    timeline = export_slices(audio, sr, timeline, output_path)
    timeline_path, csv_path = write_metadata(timeline, output_path)
    return AnalysisResult(timeline, output_path, timeline_path, csv_path)
