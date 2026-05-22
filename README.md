# SongSlice

SongSlice is a local automatic audio section slicer. It analyzes an audio file, groups repeated musical sections into neutral labels such as `A`, `B`, and `C`, exports sliced WAV files, and writes `sections.json` plus `sections.csv`.

## Install

```powershell
python -m pip install -e ".[dev]"
```

## CLI

```powershell
songslice analyze .\song.wav --out .\exports
```

Useful options:

```powershell
songslice analyze .\song.wav --out .\exports --min-section-seconds 8 --max-sections 16
```

## Web App

```powershell
songslice serve --port 8000
```

Open `http://127.0.0.1:8000`, upload an audio file, and download the slices and metadata.

## Output

SongSlice writes:

- Ordered WAV slices such as `01_A_0m00s-0m18s.wav`.
- `sections.json` with source file, duration, confidence, structure, and section details.
- `sections.csv` with one row per section.

## Benchmarking

`songslice bench` scores an analyzer against ground-truth annotations using `mir_eval`. Annotations from SALAMI and Isophonics are supported.

Create a TOML manifest pointing at your local audio + annotation files:

```toml
[[tracks]]
id = "SALAMI_10"
audio = "C:/Music/salami/10.mp3"
annotations = "C:/datasets/salami-data-public/annotations/10/parsed/textfile1_uppercase.txt"
format = "salami"

[[tracks]]
id = "isophonics_beatles_let_it_be"
audio = "C:/Music/Beatles/Let It Be.flac"
annotations = "C:/datasets/isophonics/beatles/seglab/Let_It_Be.lab"
format = "isophonics"
```

Then run:

```powershell
songslice bench --manifest .\bench_manifest.toml --report .\bench-report.json
```

The command prints a per-track table with boundary F-measure at ±0.5 s and ±3 s plus pairwise label F-measure, and writes the full report as JSON when `--report` is given. `mir_eval` is installed via the `[dev]` extras: `pip install -e ".[dev]"`.

## Local Analysis

All analysis runs on the local machine. The first analyzer combines DSP features, structural novelty, and similarity grouping. Labels are neutral form labels, not guaranteed semantic names like verse or chorus.
