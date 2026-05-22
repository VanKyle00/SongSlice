import pytest

from songslice.models import Section, SectionTimeline, TimelineValidationError


def _single_section_timeline(**overrides):
    values = {
        "source_file": "song.wav",
        "duration_seconds": 4.0,
        "overall_confidence": 0.5,
        "sections": [
            Section(1, "A", 0.0, 4.0, 0.5, 0.5),
        ],
    }
    values.update(overrides)
    return SectionTimeline(**values)


def test_timeline_serializes_structure_and_section_duration():
    timeline = SectionTimeline(
        source_file="song.wav",
        duration_seconds=8.0,
        overall_confidence=0.75,
        sections=[
            Section(1, "A", 0.0, 2.0, 0.8, 0.7, "01_A_0m00s-0m02s.wav"),
            Section(2, "B", 2.0, 5.0, 0.9, 0.8, "02_B_0m02s-0m05s.wav"),
            Section(3, "A", 5.0, 8.0, 0.85, 0.72, "03_A_0m05s-0m08s.wav"),
        ],
    )

    timeline.validate()

    assert timeline.structure == "A B A"
    assert timeline.sections[1].duration_seconds == 3.0
    assert timeline.to_dict()["sections"][0]["label"] == "A"


def test_timeline_rejects_overlapping_sections():
    timeline = SectionTimeline(
        source_file="song.wav",
        duration_seconds=4.0,
        overall_confidence=0.5,
        sections=[
            Section(1, "A", 0.0, 2.5, 0.5, 0.5),
            Section(2, "B", 2.0, 4.0, 0.5, 0.5),
        ],
    )

    with pytest.raises(TimelineValidationError, match="overlap"):
        timeline.validate()


def test_timeline_rejects_gaps_larger_than_tolerance():
    timeline = SectionTimeline(
        source_file="song.wav",
        duration_seconds=4.0,
        overall_confidence=0.5,
        sections=[
            Section(1, "A", 0.0, 1.0, 0.5, 0.5),
            Section(2, "B", 2.0, 4.0, 0.5, 0.5),
        ],
    )

    with pytest.raises(TimelineValidationError, match="gap"):
        timeline.validate()


def test_timeline_rejects_slightly_negative_section_start():
    timeline = SectionTimeline(
        source_file="song.wav",
        duration_seconds=4.0,
        overall_confidence=0.5,
        sections=[
            Section(1, "A", -0.01, 4.0, 0.5, 0.5),
        ],
    )

    with pytest.raises(TimelineValidationError, match="section starts before track start"):
        timeline.validate()


def test_timeline_rejects_slightly_over_duration_section_end():
    timeline = SectionTimeline(
        source_file="song.wav",
        duration_seconds=4.0,
        overall_confidence=0.5,
        sections=[
            Section(1, "A", 0.0, 4.01, 0.5, 0.5),
        ],
    )

    with pytest.raises(TimelineValidationError, match="section ends after track duration"):
        timeline.validate()


def test_timeline_sections_are_stored_immutably():
    sections = [Section(1, "A", 0.0, 4.0, 0.5, 0.5)]
    timeline = _single_section_timeline(sections=sections)

    sections.append(Section(2, "B", 4.0, 5.0, 0.5, 0.5))

    assert isinstance(timeline.sections, tuple)
    assert len(timeline.sections) == 1
    with pytest.raises(AttributeError):
        timeline.sections.append(Section(2, "B", 4.0, 5.0, 0.5, 0.5))


@pytest.mark.parametrize("duration_seconds", [float("nan"), float("inf")])
def test_timeline_rejects_non_finite_duration(duration_seconds):
    timeline = _single_section_timeline(duration_seconds=duration_seconds)

    with pytest.raises(TimelineValidationError, match="duration_seconds must be finite"):
        timeline.validate()


@pytest.mark.parametrize("start_seconds", [float("nan"), float("inf")])
def test_timeline_rejects_non_finite_section_start(start_seconds):
    timeline = _single_section_timeline(
        sections=[Section(1, "A", start_seconds, 4.0, 0.5, 0.5)]
    )

    with pytest.raises(TimelineValidationError, match="start_seconds must be finite"):
        timeline.validate()


@pytest.mark.parametrize("end_seconds", [float("nan"), float("inf")])
def test_timeline_rejects_non_finite_section_end(end_seconds):
    timeline = _single_section_timeline(
        sections=[Section(1, "A", 0.0, end_seconds, 0.5, 0.5)]
    )

    with pytest.raises(TimelineValidationError, match="end_seconds must be finite"):
        timeline.validate()


@pytest.mark.parametrize("tolerance_seconds", [float("nan"), float("inf")])
def test_timeline_rejects_non_finite_tolerance(tolerance_seconds):
    timeline = _single_section_timeline()

    with pytest.raises(TimelineValidationError, match="tolerance_seconds must be finite"):
        timeline.validate(tolerance_seconds=tolerance_seconds)


def test_section_serializes_snapped_to_beat_when_set():
    from songslice.models import Section

    snapped = Section(1, "A", 0.0, 2.0, 0.8, 0.7, snapped_to_beat=True)
    not_snapped = Section(2, "B", 2.0, 4.0, 0.8, 0.7)

    assert snapped.to_dict()["snapped_to_beat"] is True
    assert "snapped_to_beat" not in not_snapped.to_dict()


def test_timeline_serializes_estimated_tempo_when_set():
    from songslice.models import Section, SectionTimeline

    sections = [
        Section(1, "A", 0.0, 2.0, 0.8, 0.7),
        Section(2, "B", 2.0, 4.0, 0.8, 0.7),
    ]
    with_tempo = SectionTimeline(
        source_file="song.wav",
        duration_seconds=4.0,
        overall_confidence=0.7,
        sections=sections,
        estimated_tempo_bpm=120.0,
    )
    without_tempo = SectionTimeline(
        source_file="song.wav",
        duration_seconds=4.0,
        overall_confidence=0.7,
        sections=sections,
    )

    assert with_tempo.to_dict()["estimated_tempo_bpm"] == 120.0
    assert "estimated_tempo_bpm" not in without_tempo.to_dict()
