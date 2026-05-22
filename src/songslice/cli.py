from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

import typer
import uvicorn

from songslice.analyzers.base import AnalyzerConfig
from songslice.analyzers.hybrid_local import HybridLocalAnalyzer
from songslice.audio import load_audio
from songslice.evaluation.annotations import load as load_annotations
from songslice.evaluation.corpus import iter_tracks
from songslice.evaluation.scorer import score, score_corpus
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
    harm_threshold: float = typer.Option(
        0.5,
        "--harm-threshold",
        min=0.001,
        max=1.0,
        help="Mean harmonic Pearson-correlation threshold for grouping two sections.",
    ),
    timb_threshold: float = typer.Option(
        0.5,
        "--timb-threshold",
        min=0.001,
        max=1.0,
        help="Mean timbral Pearson-correlation threshold for grouping two sections.",
    ),
) -> None:
    """Analyze an audio file and export A/B/C slices plus metadata."""
    result = analyze_file(
        input_file,
        out,
        min_section_seconds=min_section_seconds,
        max_sections=max_sections,
        harmonic_similarity_threshold=harm_threshold,
        timbral_similarity_threshold=timb_threshold,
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


@app.command()
def bench(
    manifest: Path = typer.Option(
        ..., "--manifest", exists=True, file_okay=True, dir_okay=False, readable=True,
        help="TOML manifest mapping track IDs to audio + annotation files.",
    ),
    analyzer: str = typer.Option("hybrid_local", "--analyzer", help="Analyzer name."),
    report: Path | None = typer.Option(
        None, "--report", help="Optional path to write a JSON bench report.",
    ),
    min_section_seconds: float = typer.Option(8.0, min=0.001, help="Minimum section duration."),
    max_sections: int = typer.Option(16, min=1, help="Maximum number of sections."),
) -> None:
    """Score an analyzer against ground-truth annotations from a manifest."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    if analyzer != "hybrid_local":
        raise typer.BadParameter(f"unknown analyzer: {analyzer!r}; available: hybrid_local")

    instance = HybridLocalAnalyzer(
        AnalyzerConfig(min_section_seconds=min_section_seconds, max_sections=max_sections)
    )

    per_track: list[dict] = []
    scores = []
    typer.echo(f"{'track_id':40s}  bF@0.5  bF@3   pairF")
    for track in iter_tracks(manifest):
        try:
            audio, sr = load_audio(track.audio_path)
            predicted = instance.analyze(audio, sr, track.audio_path.name)
            reference = load_annotations(track.annotation_path, track.format)
            bench_score = score(reference, predicted)
        except Exception as exc:
            typer.echo(f"{track.id:40s}  ERROR  {exc}", err=True)
            continue
        scores.append(bench_score)
        per_track.append({"id": track.id, **asdict(bench_score)})
        typer.echo(
            f"{track.id:40s}  {bench_score.boundary_f_05:0.2f}    {bench_score.boundary_f_3:0.2f}   {bench_score.pairwise_f:0.2f}"
        )

    if not scores:
        typer.echo("No tracks scored successfully.", err=True)
        raise typer.Exit(code=1)

    corpus = score_corpus(scores)
    typer.echo(
        f"{'mean':40s}  {corpus.boundary_f_05:0.2f}    {corpus.boundary_f_3:0.2f}   {corpus.pairwise_f:0.2f}"
    )

    if report is not None:
        report.write_text(
            json.dumps(
                {
                    "analyzer": instance.describe(),
                    "tracks": per_track,
                    "corpus": asdict(corpus),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        typer.echo(f"Wrote report to {report}")
