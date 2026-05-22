import numpy as np
import pytest

from songslice.analyzers.base import AnalyzerConfig
from songslice.analyzers.hybrid_local import HybridLocalAnalyzer


def _assert_times_close(actual, expected, tolerance=0.2):
    assert len(actual) == len(expected)
    for actual_time, expected_time in zip(actual, expected):
        assert actual_time == pytest.approx(expected_time, abs=tolerance)


def test_hybrid_analyzer_returns_valid_timeline_for_ambiguous_audio(sine_wave):
    audio = sine_wave(220, 3.0)
    analyzer = HybridLocalAnalyzer(AnalyzerConfig(min_section_seconds=1.0, max_sections=6))

    timeline = analyzer.analyze(audio, 22050, "tone.wav")

    timeline.validate()
    assert timeline.source_file == "tone.wav"
    assert len(timeline.sections) <= 2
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
        )
    )

    timeline = analyzer.analyze(audio, 22050, "abab.wav")

    timeline.validate(tolerance_seconds=0.15)
    labels = [section.label for section in timeline.sections]
    boundaries = [
        timeline.sections[0].start_seconds,
        *[section.end_seconds for section in timeline.sections],
    ]
    assert timeline.structure == "A B A B"
    assert labels[0] == labels[2]
    assert labels[1] == labels[3]
    assert labels[0] != labels[1]
    _assert_times_close(boundaries, [0.0, 1.5, 3.0, 4.5, 6.0])


def test_hybrid_analyzer_honors_single_section_limit(sine_wave):
    audio = np.concatenate([sine_wave(220, 1.5), sine_wave(440, 1.5)])
    analyzer = HybridLocalAnalyzer(AnalyzerConfig(min_section_seconds=1.0, max_sections=1))

    timeline = analyzer.analyze(audio, 22050, "single.wav")

    timeline.validate()
    assert timeline.structure == "A"
    assert len(timeline.sections) == 1
    assert timeline.sections[0].start_seconds == 0.0
    assert timeline.sections[0].end_seconds == pytest.approx(3.0)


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
