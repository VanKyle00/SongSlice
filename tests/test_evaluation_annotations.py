from __future__ import annotations

from pathlib import Path

import pytest

from songslice.evaluation.annotations import load, load_isophonics, load_salami


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_load_salami_parses_uppercase_textfile(tmp_path):
    contents = "0.0\tA\n4.5\tB\n9.0\tA\n13.5\tEnd\n"
    path = _write(tmp_path / "textfile1_uppercase.txt", contents)

    timeline = load_salami(path)

    assert timeline.source_file == path.name
    labels = [section.label for section in timeline.sections]
    starts = [section.start_seconds for section in timeline.sections]
    ends = [section.end_seconds for section in timeline.sections]
    assert labels == ["A", "B", "A"]
    assert starts == [0.0, 4.5, 9.0]
    assert ends == [4.5, 9.0, 13.5]
    assert timeline.duration_seconds == 13.5


def test_load_salami_maps_repeated_named_labels_to_same_letter(tmp_path):
    contents = "0.0\tverse\n8.0\tchorus\n16.0\tverse\n24.0\tEnd\n"
    path = _write(tmp_path / "textfile1.txt", contents)

    timeline = load_salami(path)

    labels = [section.label for section in timeline.sections]
    assert labels == ["A", "B", "A"]


def test_load_isophonics_parses_triples(tmp_path):
    contents = "0.0 4.5 verse\n4.5 9.0 chorus\n9.0 13.5 verse\n"
    path = _write(tmp_path / "song.lab", contents)

    timeline = load_isophonics(path)

    labels = [section.label for section in timeline.sections]
    durations = [section.duration_seconds for section in timeline.sections]
    assert labels == ["A", "B", "A"]
    assert durations == [4.5, 4.5, 4.5]


def test_load_dispatches_on_format(tmp_path):
    salami_path = _write(tmp_path / "s.txt", "0.0\tA\n2.0\tEnd\n")
    iso_path = _write(tmp_path / "i.lab", "0.0 2.0 verse\n")

    salami = load(salami_path, format="salami")
    iso = load(iso_path, format="isophonics")

    assert salami.structure == "A"
    assert iso.structure == "A"


def test_load_salami_raises_on_malformed_line(tmp_path):
    contents = "0.0\tA\nthis-is-not-valid\n4.0\tEnd\n"
    path = _write(tmp_path / "bad.txt", contents)

    with pytest.raises(ValueError, match="malformed"):
        load_salami(path)
