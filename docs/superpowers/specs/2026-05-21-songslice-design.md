# SongSlice Design

Date: 2026-05-21

## Goal

SongSlice is a local tool that takes an audio file, detects musical sections automatically, slices the audio into those sections, and exports both audio files and machine-readable timeline metadata.

The first version supports both a friendly local web workflow and developer-facing CLI/API usage. All analysis runs locally on the user's machine.

## Scope

In scope for v1:

- Local automatic section detection for broad "any song" support.
- Neutral section labels such as `A`, `B`, `C`, and `D` instead of strict `intro`, `verse`, `chorus`, `bridge`, and `outro` names.
- Audio slice export with ordered filenames.
- Timeline export as `sections.json` and `sections.csv`.
- A reusable Python core library.
- A CLI entry point.
- A local API used by the web app.
- A local web app for upload, progress, result timeline, and downloads.
- Confidence values for detected boundaries and section grouping.

Out of scope for v1:

- Cloud analysis services.
- Manual waveform editing as a required workflow.
- Perfect semantic role detection, such as guaranteeing that a repeated `C` section is a chorus.
- Multi-user hosting, authentication, accounts, or remote storage.

## Product Behavior

The default v1 workflow is automatic:

1. The user uploads or passes an audio file.
2. SongSlice decodes and analyzes the audio locally.
3. SongSlice builds a section timeline with ordered boundaries, neutral labels, and confidence scores.
4. SongSlice exports sliced audio files.
5. SongSlice writes `sections.json` and `sections.csv`.
6. The web UI shows the timeline and download links; the CLI prints a concise summary.

Primary labels are form labels:

- `A`
- `B`
- `C`
- `D`
- Additional letters as needed

The same letter means two sections are musically similar enough to be grouped together. A song might produce a structure like `A B C B C D C`. If the song has no clear repetition, the output may be `A B C D` with lower grouping confidence.

Example slice names:

- `01_A_0m00s-0m18s.wav`
- `02_B_0m18s-0m52s.wav`
- `03_C_0m52s-1m20s.wav`
- `04_B_1m20s-1m54s.wav`

The metadata may include future optional hints such as `possible_role`, but v1 should not depend on semantic labels.

## Architecture

SongSlice should be built around a reusable Python core package. The web app, CLI, and API all call that package so detection behavior stays consistent.

```mermaid
flowchart LR
  A["Audio file"] --> B["Core library"]
  B --> C["Preprocessing: decode, resample, loudness"]
  C --> D["Analyzer plugin: DSP + local ML"]
  D --> E["Section timeline: labels, times, confidence"]
  E --> F["Slice exporter"]
  F --> G["Audio slices"]
  E --> H["JSON / CSV metadata"]

  I["Web app"] --> K["Local API"]
  K --> B
  J["CLI"] --> B
```

## Components

### Core

The core package owns:

- Audio decoding.
- Resampling and preprocessing.
- Feature extraction.
- Boundary candidate generation.
- Section grouping.
- Timeline validation.
- Audio slicing.
- Metadata export.

The core is the source of truth for analysis and export behavior.

### Analyzer Plugins

Analyzers use a plugin-shaped interface. The first analyzer is `hybrid_local`.

`hybrid_local` combines:

- DSP features for timing and boundary candidates.
- Local audio features or embeddings for similarity.
- Repetition-aware grouping to assign `A`, `B`, `C` labels.
- Confidence scoring for boundaries and group membership.

The interface should allow later analyzers, such as:

- `dsp_fast`: lighter and faster, lower accuracy.
- `local_model_strong`: larger local model, slower but potentially better grouping.

### CLI

The CLI should expose a command like:

```powershell
songslice analyze .\song.wav --out .\exports
```

It writes:

- Sliced audio files.
- `sections.json`.
- `sections.csv`.

It also prints a short structure summary such as:

```text
Detected structure: A B C B C D C
Exported 7 slices to .\exports
Overall confidence: 0.72
```

### Local API

The API is a thin local layer used by the web app. It should avoid duplicating analysis logic.

Expected capabilities:

- Submit an audio file for analysis.
- Report processing progress.
- Retrieve the timeline.
- Retrieve exported slice files and metadata.

### Web App

The web app provides:

- Audio file upload.
- Analysis progress.
- Result timeline with A/B/C labels and confidence.
- Download links for slices and metadata.

Manual boundary editing is not required for v1. The UI can still expose confidence so users understand when the automatic result is uncertain.

## Data Model

A section timeline should include:

- `source_file`
- `duration_seconds`
- `overall_confidence`
- `sections`

Each section should include:

- `index`
- `label`
- `start_seconds`
- `end_seconds`
- `duration_seconds`
- `boundary_confidence`
- `group_confidence`
- `slice_file`

Example:

```json
{
  "source_file": "song.wav",
  "duration_seconds": 182.4,
  "overall_confidence": 0.72,
  "sections": [
    {
      "index": 1,
      "label": "A",
      "start_seconds": 0.0,
      "end_seconds": 18.2,
      "duration_seconds": 18.2,
      "boundary_confidence": 0.81,
      "group_confidence": 0.69,
      "slice_file": "01_A_0m00s-0m18s.wav"
    }
  ]
}
```

## Error Handling

The tool should return clear failures for:

- Unsupported or corrupt audio files.
- Files that cannot be decoded.
- Output directories that cannot be written.
- Analysis jobs interrupted before completion.

The analyzer should not crash just because a song is ambiguous. If boundaries or grouping are uncertain, it should produce a valid lower-confidence timeline.

Timeline validation should enforce:

- Sections are ordered.
- Sections do not overlap.
- Section times stay inside the audio duration.
- The timeline covers the track, allowing only tiny rounding gaps.
- Each exported slice maps to exactly one timeline section.

## Testing

Automated tests should cover:

- Audio decoding and export create valid files with expected durations.
- Timeline segments are ordered, non-overlapping, and cover the track.
- Repeated synthetic sections are grouped under the same letter.
- CLI writes slices, `sections.json`, and `sections.csv`.
- API can submit a file and retrieve analysis results.
- Ambiguous audio still produces valid A/B/C sections with confidence instead of crashing.

Manual QA should use a small set of real songs or representative sample audio to judge whether the A/B/C map feels plausible.

## Implementation Notes

The first implementation should favor a moderate local DSP/ML stack: strong enough to produce useful automatic grouping while avoiding heavy model downloads or cloud dependencies.

Likely Python-side building blocks include audio decoding/export, numerical feature extraction, clustering/similarity analysis, and a small local server for the web workflow. Final library choices should be made during implementation planning after checking project setup and platform constraints.
