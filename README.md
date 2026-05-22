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

## Local Analysis

All analysis runs on the local machine. The first analyzer combines DSP features, structural novelty, and similarity grouping. Labels are neutral form labels, not guaranteed semantic names like verse or chorus.
