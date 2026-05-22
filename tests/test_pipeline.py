import csv
import json

import pytest

from songslice.pipeline import analyze_file


def test_analyze_file_exports_slices_and_metadata(tmp_path, sine_wave, write_wav):
    input_path = tmp_path / "song.wav"
    write_wav(input_path, sine_wave(220, 2.5), 22050)
    output_dir = tmp_path / "exports"

    result = analyze_file(
        input_path,
        output_dir,
        min_section_seconds=1.0,
        max_sections=4,
    )

    assert result.timeline_path == output_dir / "sections.json"
    assert result.csv_path == output_dir / "sections.csv"
    assert result.timeline_path.exists()
    assert result.csv_path.exists()
    assert result.timeline.sections
    assert all((output_dir / section.slice_file).exists() for section in result.timeline.sections)

    payload = json.loads(result.timeline_path.read_text(encoding="utf-8"))
    assert payload["structure"] == result.timeline.structure
    assert payload == result.timeline.to_dict()

    rows = list(csv.DictReader(result.csv_path.open(encoding="utf-8")))
    assert len(rows) == len(result.timeline.sections)
    for row, section in zip(rows, result.timeline.sections):
        section_payload = section.to_dict()
        assert row["index"] == str(section_payload["index"])
        assert row["label"] == section_payload["label"]
        assert row["slice_file"] == section_payload["slice_file"]
        assert row["start_seconds"] == str(section_payload["start_seconds"])
        assert row["end_seconds"] == str(section_payload["end_seconds"])
        assert row["duration_seconds"] == str(section_payload["duration_seconds"])
        assert row["boundary_confidence"] == str(section_payload["boundary_confidence"])
        assert row["group_confidence"] == str(section_payload["group_confidence"])


def test_analyze_file_propagates_export_failure_without_metadata(
    tmp_path,
    sine_wave,
    write_wav,
    monkeypatch,
):
    input_path = tmp_path / "song.wav"
    write_wav(input_path, sine_wave(220, 2.5), 22050)
    output_dir = tmp_path / "exports"

    def raise_export_failure(*args, **kwargs):
        raise RuntimeError("export failed")

    monkeypatch.setattr("songslice.pipeline.export_slices", raise_export_failure)

    with pytest.raises(RuntimeError, match="export failed"):
        analyze_file(
            input_path,
            output_dir,
            min_section_seconds=1.0,
            max_sections=4,
        )

    assert not (output_dir / "sections.json").exists()
    assert not (output_dir / "sections.csv").exists()
