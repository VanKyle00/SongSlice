from __future__ import annotations

import numpy as np
import pytest

from songslice.analyzers.base import AnalyzerConfig
from songslice.analyzers.hybrid_local import HybridLocalAnalyzer
from songslice.evaluation.annotations import load_isophonics
from songslice.evaluation.scorer import score


def _abab_audio(sine_wave, seconds_per_section: float = 1.5) -> np.ndarray:
    section_a_partial = sine_wave(220, seconds_per_section)
    section_b_partial = sine_wave(440, seconds_per_section)
    return np.concatenate([section_a_partial, section_b_partial, section_a_partial, section_b_partial])


def test_hybrid_analyzer_returns_valid_timeline_for_ambiguous_audio(sine_wave):
    audio = sine_wave(220, 3.0)
    analyzer = HybridLocalAnalyzer(AnalyzerConfig(min_section_seconds=1.0, max_sections=6))

    timeline = analyzer.analyze(audio, 22050, "tone.wav")

    timeline.validate(tolerance_seconds=0.15)
    assert timeline.source_file == "tone.wav"
    assert timeline.sections[0].label == "A"
    assert timeline.overall_confidence >= 0.0


def test_hybrid_analyzer_groups_repeated_synthetic_sections(sine_wave):
    audio = _abab_audio(sine_wave, seconds_per_section=1.5)
    analyzer = HybridLocalAnalyzer(
        AnalyzerConfig(min_section_seconds=1.0, max_sections=8, checkerboard_half_beats=4)
    )

    timeline = analyzer.analyze(audio, 22050, "abab.wav")

    timeline.validate(tolerance_seconds=0.2)
    labels = [section.label for section in timeline.sections]
    assert len(timeline.sections) >= 3
    assert labels[0] == "A"
    repeated = labels.count(labels[0])
    assert repeated >= 2


def test_hybrid_analyzer_honors_single_section_limit(sine_wave):
    audio = np.concatenate([sine_wave(220, 1.5), sine_wave(440, 1.5)])
    analyzer = HybridLocalAnalyzer(AnalyzerConfig(min_section_seconds=1.0, max_sections=1))

    timeline = analyzer.analyze(audio, 22050, "single.wav")

    timeline.validate()
    assert timeline.structure == "A"
    assert len(timeline.sections) == 1


def test_hybrid_analyzer_falls_back_to_fixed_hop_on_short_clip(sine_wave):
    audio = sine_wave(220, 1.0)
    analyzer = HybridLocalAnalyzer(AnalyzerConfig(min_section_seconds=0.3, max_sections=4))

    timeline = analyzer.analyze(audio, 22050, "short.wav")

    timeline.validate(tolerance_seconds=0.15)
    assert timeline.estimated_tempo_bpm is None
    assert all(section.snapped_to_beat is None for section in timeline.sections)


def test_hybrid_analyzer_describe_returns_name_and_config():
    analyzer = HybridLocalAnalyzer(AnalyzerConfig(min_section_seconds=4.0, max_sections=10))

    description = analyzer.describe()

    assert description["name"] == "hybrid_local"
    assert description["supports_beat_sync"] is True
    assert description["config"]["min_section_seconds"] == 4.0
    assert description["config"]["max_sections"] == 10


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"min_section_seconds": 0.0}, "min_section_seconds must be greater than 0"),
        ({"max_sections": 0}, "max_sections must be at least 1"),
        ({"hop_length": 0}, "hop_length must be greater than 0"),
        ({"checkerboard_half_beats": 0}, "checkerboard_half_beats must be at least 1"),
        ({"boundary_snap_beats": -1}, "boundary_snap_beats must be non-negative"),
        ({"max_groups": 1}, "max_groups must be at least 2"),
    ],
)
def test_analyzer_config_rejects_invalid_values(kwargs, message):
    with pytest.raises(ValueError, match=message):
        AnalyzerConfig(**kwargs)


def test_analyzer_config_accepts_new_defaults():
    config = AnalyzerConfig()
    assert config.use_beat_sync is True
    assert config.checkerboard_half_beats == 16
    assert config.boundary_snap_beats == 2
    assert config.max_groups == 8


@pytest.mark.parametrize(
    ("audio", "sr", "message"),
    [
        (np.array([0.0], dtype=np.float32), 0, "sample rate must be positive"),
        (np.array([[0.0]], dtype=np.float32), 22050, "audio must be a 1-dimensional array"),
        (np.array([], dtype=np.float32), 22050, "audio must contain at least one sample"),
        (np.array([0.0, np.nan], dtype=np.float32), 22050, "audio samples must be finite"),
        (np.array([0.0, np.inf], dtype=np.float32), 22050, "audio samples must be finite"),
    ],
)
def test_hybrid_analyzer_rejects_invalid_audio_inputs(audio, sr, message):
    analyzer = HybridLocalAnalyzer(AnalyzerConfig(min_section_seconds=1.0))

    with pytest.raises(ValueError, match=message):
        analyzer.analyze(audio, sr, "invalid.wav")


def test_hybrid_analyzer_beats_baseline_on_fixture():
    import soundfile as sf

    audio, sr = sf.read("tests/fixtures/bench/synth_aba.wav", dtype="float32")
    reference = load_isophonics("tests/fixtures/bench/synth_aba.lab")
    analyzer = HybridLocalAnalyzer(
        AnalyzerConfig(min_section_seconds=1.0, max_sections=8, checkerboard_half_beats=4)
    )

    predicted = analyzer.analyze(audio, int(sr), "synth_aba.wav")

    result = score(reference, predicted)
    assert result.boundary_f_3 >= 0.5
