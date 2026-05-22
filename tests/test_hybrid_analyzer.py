import numpy as np

from songslice.analyzers.base import AnalyzerConfig
from songslice.analyzers.hybrid_local import HybridLocalAnalyzer


def test_hybrid_analyzer_returns_valid_timeline_for_ambiguous_audio(sine_wave):
    audio = sine_wave(220, 3.0)
    analyzer = HybridLocalAnalyzer(AnalyzerConfig(min_section_seconds=1.0, max_sections=6))

    timeline = analyzer.analyze(audio, 22050, "tone.wav")

    timeline.validate()
    assert timeline.source_file == "tone.wav"
    assert timeline.sections[0].label == "A"
    assert timeline.overall_confidence >= 0.0


def test_hybrid_analyzer_groups_repeated_synthetic_sections(sine_wave):
    section_a = sine_wave(220, 1.5)
    section_b = sine_wave(440, 1.5)
    audio = np.concatenate([section_a, section_b, section_a, section_b])
    analyzer = HybridLocalAnalyzer(
        AnalyzerConfig(
            min_section_seconds=1.0,
            max_sections=8,
            novelty_percentile=55.0,
            similarity_threshold=0.84,
        )
    )

    timeline = analyzer.analyze(audio, 22050, "abab.wav")

    timeline.validate(tolerance_seconds=0.15)
    assert len(timeline.sections) >= 3
    assert timeline.structure.count("A") >= 2
