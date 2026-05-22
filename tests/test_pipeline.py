import csv
import json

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

    rows = list(csv.DictReader(result.csv_path.open(encoding="utf-8")))
    assert rows[0]["label"] == result.timeline.sections[0].label
