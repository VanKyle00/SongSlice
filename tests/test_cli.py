from typer.testing import CliRunner

from songslice.cli import app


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
    assert (output_dir / "sections.json").exists()
    assert (output_dir / "sections.csv").exists()
