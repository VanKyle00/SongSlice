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
    audio = _abab_audio(sine_wave, seconds_per_section=3.0)
    analyzer = HybridLocalAnalyzer(
        AnalyzerConfig(min_section_seconds=2.0, max_sections=8, checkerboard_half_beats=4)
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
    assert description["config"]["harmonic_similarity_threshold"] == 0.5
    assert description["config"]["timbral_similarity_threshold"] == 0.5


def _white_noise(seconds: float, sr: int = 22050, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    samples = int(seconds * sr)
    return (0.3 * rng.standard_normal(samples)).astype(np.float32)


def test_hybrid_analyzer_splits_same_pitch_different_timbre(sine_wave):
    # Two sections share pitch (chroma) but differ wildly in timbre (sine vs noise).
    # The two-axis grouping must NOT merge them, even though chroma is similar.
    sine = sine_wave(220, 2.0)
    noise = _white_noise(2.0)
    audio = np.concatenate([sine, noise, sine, noise])
    analyzer = HybridLocalAnalyzer(
        AnalyzerConfig(min_section_seconds=1.0, max_sections=8, checkerboard_half_beats=4)
    )

    timeline = analyzer.analyze(audio, 22050, "sine_noise.wav")

    timeline.validate(tolerance_seconds=0.25)
    labels = [s.label for s in timeline.sections]
    # We expect at least two distinct labels because timbre differs sharply.
    assert len(set(labels)) >= 2


def test_hybrid_analyzer_labels_instrumental_opener_as_intro(sine_wave):
    # 6s of low-harmonic-energy noise (instrumental proxy) followed by 12s of
    # strong sine (vocal proxy). The opener should be relabeled "Intro".
    sr = 22050
    rng = np.random.default_rng(0)
    instr = (0.05 * rng.standard_normal(int(6.0 * sr))).astype(np.float32)
    vocal = sine_wave(330, 12.0)
    audio = np.concatenate([instr, vocal])
    analyzer = HybridLocalAnalyzer(
        AnalyzerConfig(min_section_seconds=2.0, max_sections=6, checkerboard_half_beats=4)
    )

    timeline = analyzer.analyze(audio, sr, "intro.wav")

    timeline.validate(tolerance_seconds=0.3)
    assert timeline.sections[0].label == "Intro"
    # The next section should not be relabeled.
    assert timeline.sections[1].label != "Intro"


def test_hybrid_analyzer_does_not_label_vocal_opener_as_intro(sine_wave):
    # Same vocal energy throughout: no intro should be triggered.
    audio = sine_wave(330, 18.0)
    analyzer = HybridLocalAnalyzer(
        AnalyzerConfig(min_section_seconds=2.0, max_sections=6, checkerboard_half_beats=4)
    )

    timeline = analyzer.analyze(audio, 22050, "uniform.wav")

    timeline.validate(tolerance_seconds=0.3)
    assert all(s.label != "Intro" for s in timeline.sections)


def test_hybrid_analyzer_merges_adjacent_duplicate_labels(sine_wave):
    # A single 6s sine wave should not produce repeated adjacent labels in the
    # output: the analyzer detects internal boundaries, but identical content
    # gets the same label and merging collapses consecutive duplicates.
    audio = sine_wave(220, 6.0)
    analyzer = HybridLocalAnalyzer(
        AnalyzerConfig(min_section_seconds=1.0, max_sections=8, checkerboard_half_beats=4)
    )

    timeline = analyzer.analyze(audio, 22050, "tone.wav")

    timeline.validate(tolerance_seconds=0.25)
    labels = [s.label for s in timeline.sections]
    # No two adjacent sections may share a label.
    for prev, curr in zip(labels, labels[1:]):
        assert prev != curr, f"adjacent duplicate label {prev!r} found in {labels}"
    # Indexes are sequential after the merge.
    assert [s.index for s in timeline.sections] == list(range(1, len(timeline.sections) + 1))


def test_hybrid_analyzer_splits_same_timbre_different_pitch(sine_wave):
    # Two sections share timbre (both sine waves at similar amplitude) but
    # differ in pitch (chroma). The two-axis grouping must NOT merge them.
    low = sine_wave(220, 2.0)
    high = sine_wave(660, 2.0)
    audio = np.concatenate([low, high, low, high])
    analyzer = HybridLocalAnalyzer(
        AnalyzerConfig(min_section_seconds=1.0, max_sections=8, checkerboard_half_beats=4)
    )

    timeline = analyzer.analyze(audio, 22050, "pitch.wav")

    timeline.validate(tolerance_seconds=0.25)
    labels = [s.label for s in timeline.sections]
    assert len(set(labels)) >= 2


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"min_section_seconds": 0.0}, "min_section_seconds must be greater than 0"),
        ({"max_sections": 0}, "max_sections must be at least 1"),
        ({"hop_length": 0}, "hop_length must be greater than 0"),
        ({"checkerboard_half_beats": 0}, "checkerboard_half_beats must be at least 1"),
        ({"boundary_snap_beats": -1}, "boundary_snap_beats must be non-negative"),
        ({"max_groups": 1}, "max_groups must be at least 2"),
        (
            {"harmonic_similarity_threshold": 0.0},
            r"harmonic_similarity_threshold must be in \(0, 1\]",
        ),
        (
            {"harmonic_similarity_threshold": 1.5},
            r"harmonic_similarity_threshold must be in \(0, 1\]",
        ),
        (
            {"timbral_similarity_threshold": 0.0},
            r"timbral_similarity_threshold must be in \(0, 1\]",
        ),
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


def _grouping_analyzer(**kwargs) -> HybridLocalAnalyzer:
    return HybridLocalAnalyzer(AnalyzerConfig(min_section_seconds=1.0, **kwargs))


def _block_affinity() -> np.ndarray:
    # 4 segments: {0,2} mutually similar, {1,3} mutually similar, cross-pairs not.
    return np.array(
        [
            [1.0, 0.0, 0.9, 0.0],
            [0.0, 1.0, 0.0, 0.9],
            [0.9, 0.0, 1.0, 0.0],
            [0.0, 0.9, 0.0, 1.0],
        ]
    )


def test_group_segments_splits_two_clusters():
    analyzer = _grouping_analyzer(max_groups=8)
    affinity = _block_affinity()

    groups, _ = analyzer._group_segments(affinity, affinity.copy())

    assert sorted(sorted(g) for g in groups) == [[0, 2], [1, 3]]


def test_group_segments_honors_n_label_groups_override():
    analyzer = _grouping_analyzer(max_groups=8, n_label_groups=1)
    affinity = _block_affinity()

    groups, _ = analyzer._group_segments(affinity, affinity.copy())

    assert len(groups) == 1
    assert sorted(groups[0]) == [0, 1, 2, 3]


def test_group_segments_is_deterministic():
    analyzer = _grouping_analyzer(max_groups=8)
    rng = np.random.default_rng(0)
    base = rng.random((6, 6))
    sym = np.clip((base + base.T) / 2.0, 0.0, 1.0)
    np.fill_diagonal(sym, 1.0)

    groups_a, _ = analyzer._group_segments(sym, sym.copy())
    groups_b, _ = analyzer._group_segments(sym, sym.copy())

    assert [sorted(g) for g in groups_a] == [sorted(g) for g in groups_b]


def test_group_segments_two_segment_floor():
    analyzer = _grouping_analyzer(max_groups=8)
    high = np.array([[1.0, 0.8], [0.8, 1.0]])
    low = np.array([[1.0, 0.2], [0.2, 1.0]])

    groups_high, _ = analyzer._group_segments(high, high.copy())
    groups_low, _ = analyzer._group_segments(low, low.copy())

    assert sorted(sorted(g) for g in groups_high) == [[0, 1]]
    assert sorted(sorted(g) for g in groups_low) == [[0], [1]]
