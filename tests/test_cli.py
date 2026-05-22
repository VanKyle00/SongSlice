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


import json
import textwrap


def test_cli_bench_runs_against_manifest(tmp_path, sine_wave, write_wav):
    audio_path = tmp_path / "abab.wav"
    annot_path = tmp_path / "abab.lab"
    section_a_partial = sine_wave(220, 1.5)
    section_b_partial = sine_wave(440, 1.5)
    import numpy as np

    write_wav(audio_path, np.concatenate([section_a_partial, section_b_partial, section_a_partial, section_b_partial]), 22050)
    annot_path.write_text("0.0 1.5 A\n1.5 3.0 B\n3.0 4.5 A\n4.5 6.0 B\n", encoding="utf-8")

    manifest = tmp_path / "manifest.toml"
    manifest.write_text(
        textwrap.dedent(
            f"""
            [[tracks]]
            id = "abab"
            audio = "{audio_path.as_posix()}"
            annotations = "{annot_path.as_posix()}"
            format = "isophonics"
            """
        ).strip(),
        encoding="utf-8",
    )
    report_path = tmp_path / "report.json"

    result = CliRunner().invoke(
        app,
        [
            "bench",
            "--manifest",
            str(manifest),
            "--report",
            str(report_path),
            "--min-section-seconds",
            "1.0",
            "--max-sections",
            "8",
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert "abab" in result.stdout
    assert "mean" in result.stdout
    assert report_path.exists()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["tracks"][0]["id"] == "abab"
    assert "boundary_f_3" in payload["tracks"][0]
    assert "corpus" in payload


def test_cli_bench_exits_1_when_no_tracks_succeed(tmp_path):
    manifest = tmp_path / "empty.toml"
    manifest.write_text(
        textwrap.dedent(
            f"""
            [[tracks]]
            id = "ghost"
            audio = "{(tmp_path / 'no.wav').as_posix()}"
            annotations = "{(tmp_path / 'no.lab').as_posix()}"
            format = "isophonics"
            """
        ).strip(),
        encoding="utf-8",
    )

    result = CliRunner().invoke(app, ["bench", "--manifest", str(manifest)])

    assert result.exit_code == 1
