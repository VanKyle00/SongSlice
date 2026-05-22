from typer.testing import CliRunner

from songslice.cli import app


def _stub_analyze_file(monkeypatch):
    calls = []

    def fail_if_called(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("analyze_file should not be called for invalid usage")

    monkeypatch.setattr("songslice.cli.analyze_file", fail_if_called)
    return calls


def test_cli_help_lists_app_and_analyze_command():
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "Local automatic audio section slicing" in result.stdout
    assert "analyze" in result.stdout


def test_cli_analyze_writes_outputs(tmp_path, sine_wave, write_wav):
    input_path = tmp_path / "song.wav"
    output_dir = tmp_path / "exports"
    write_wav(input_path, sine_wave(220, 2.5), 22050)

    result = CliRunner().invoke(
        app,
        [
            "analyze",
            str(input_path),
            "--out",
            str(output_dir),
            "--min-section-seconds",
            "1.0",
            "--max-sections",
            "4",
        ],
    )

    assert result.exit_code == 0
    assert "Detected structure:" in result.stdout
    assert "Exported " in result.stdout
    assert " slices to " in result.stdout
    assert "Overall confidence:" in result.stdout
    assert (output_dir / "sections.json").exists()
    assert (output_dir / "sections.csv").exists()


def test_cli_rejects_directory_input_before_analysis(tmp_path, monkeypatch):
    calls = _stub_analyze_file(monkeypatch)

    result = CliRunner().invoke(app, ["analyze", str(tmp_path)])

    assert result.exit_code != 0
    assert calls == []


def test_cli_rejects_invalid_min_section_seconds_before_analysis(tmp_path, monkeypatch):
    input_path = tmp_path / "song.wav"
    input_path.write_bytes(b"not analyzed")
    calls = _stub_analyze_file(monkeypatch)

    result = CliRunner().invoke(
        app,
        ["analyze", str(input_path), "--min-section-seconds", "0"],
    )

    assert result.exit_code != 0
    assert calls == []


def test_cli_rejects_invalid_max_sections_before_analysis(tmp_path, monkeypatch):
    input_path = tmp_path / "song.wav"
    input_path.write_bytes(b"not analyzed")
    calls = _stub_analyze_file(monkeypatch)

    result = CliRunner().invoke(
        app,
        ["analyze", str(input_path), "--max-sections", "0"],
    )

    assert result.exit_code != 0
    assert calls == []
