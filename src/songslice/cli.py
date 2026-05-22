from __future__ import annotations

from pathlib import Path

import typer
import uvicorn

from songslice.pipeline import analyze_file


app = typer.Typer(help="Local automatic audio section slicing.")


@app.callback()
def main() -> None:
    """Local automatic audio section slicing."""


@app.command()
def analyze(
    input_file: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Audio file to analyze.",
    ),
    out: Path = typer.Option(Path("exports"), "--out", "-o", help="Output directory."),
    min_section_seconds: float = typer.Option(8.0, min=0.001, help="Minimum section duration."),
    max_sections: int = typer.Option(16, min=1, help="Maximum number of sections."),
) -> None:
    """Analyze an audio file and export A/B/C slices plus metadata."""
    result = analyze_file(
        input_file,
        out,
        min_section_seconds=min_section_seconds,
        max_sections=max_sections,
    )
    typer.echo(f"Detected structure: {result.timeline.structure}")
    typer.echo(f"Exported {len(result.timeline.sections)} slices to {result.output_dir}")
    typer.echo(f"Overall confidence: {result.timeline.overall_confidence:.2f}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Host for the local web app."),
    port: int = typer.Option(8000, help="Port for the local web app."),
) -> None:
    """Run the local SongSlice web app."""
    typer.echo(f"Serving SongSlice at http://{host}:{port}")
    uvicorn.run("songslice.api:app", host=host, port=port)
