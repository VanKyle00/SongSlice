import pytest

from songslice.models import Section, SectionTimeline, TimelineValidationError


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
