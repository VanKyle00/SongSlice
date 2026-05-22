# Accurate Section Slicing Design

Date: 2026-05-21

## Goal

Replace the naive frame-diff novelty and greedy nearest-centroid grouping in `HybridLocalAnalyzer` with a measurement-driven classical structural-segmentation pipeline, and add a benchmark harness so every change to the analyzer is scored against ground-truth annotations from SALAMI and Isophonics. The first version improves the default DSP analyzer; pre-trained-embedding analyzers are explicitly out of scope here and remain a future opt-in extra.

## Scope

In scope:

- A new `evaluation` package containing annotation loaders for SALAMI and Isophonics, a thin wrapper around `mir_eval.segment`, and a manifest-driven corpus iterator.
- A new `songslice bench` CLI subcommand that runs an analyzer over a corpus and reports boundary F-measure at ±0.5 s and ±3 s plus pairwise label F-measure.
- A rewritten `HybridLocalAnalyzer` using HPSS-derived features, beat-synchronous frames, self-similarity matrices, Foote checkerboard novelty for boundaries, downbeat-aware snapping, and Laplacian spectral clustering for grouping.
- A small refactor of the `Analyzer` Protocol so future analyzers plug in without touching the pipeline.
- A committed synthetic-audio fixture plus annotations so a regression test can enforce that bench scores stay above a baseline.
- Additive data-model fields for estimated tempo and per-section beat-snap flag.

Out of scope:

- MSAF integration.
- Pre-trained embedding analyzers (OpenL3, MERT, CLAP). These remain an opt-in follow-up per the `songslice-embedding-policy` decision.
- Real downbeat tracking via `madmom` (heavy and unstable on Windows).
- Shipping any copyrighted audio. The bench command consumes a user-supplied manifest pointing at a local music library.
- Changes to the web UI, API, or pipeline beyond the analyzer rewrite.

## Architecture

```text
src/songslice/
  analyzers/
    base.py              # refactor: enrich AnalyzerConfig + tighten Protocol
    hybrid_local.py      # rewrite internals; same Analyzer interface
  evaluation/            # NEW package
    __init__.py
    annotations.py       #   parse SALAMI + Isophonics annotation files into SectionTimeline
    scorer.py            #   wrap mir_eval.segment; return BenchScore dataclass
    corpus.py            #   resolve (audio_file, annotation_file) pairs from a manifest
  cli.py                 # add `songslice bench` command
  models.py              # additive: estimated_tempo_bpm, snapped_to_beat
tests/
  test_evaluation_annotations.py   # NEW
  test_evaluation_scorer.py        # NEW
  test_evaluation_corpus.py        # NEW
  test_hybrid_analyzer.py          # extend with regression-against-fixture test
  fixtures/bench/                  # NEW: tiny synthetic audio + hand-written annotations
```

### Bench data flow

```text
manifest (TOML) → corpus.iter_tracks() → for each track:
  audio.load_audio(track.audio_path)
  → HybridLocalAnalyzer.analyze() → predicted SectionTimeline
  annotations.load(track.annotation_path, track.format) → reference SectionTimeline
  scorer.score(reference, predicted) → BenchScore
aggregate → bench report (per-track + corpus mean)
```

## Components

### `Analyzer` Protocol Refactor

`AnalyzerConfig` gains the new fields the rewritten pipeline needs and drops fields that no longer apply:

```python
@dataclass(frozen=True)
class AnalyzerConfig:
    min_section_seconds: float = 8.0
    max_sections: int = 16
    hop_length: int = 512
    use_beat_sync: bool = True
    checkerboard_half_beats: int = 16
    boundary_snap_beats: int = 2
    max_groups: int = 8
```

Removed: `novelty_percentile`, `similarity_threshold`. SongSlice is pre-1.0 and no external callers depend on these fields; tests that referenced them are rewritten as part of this work.

The `Analyzer` Protocol gains:

- `supports_beat_sync: bool` — class attribute. Future analyzers (e.g., embedding-based) may set this to `False`.
- `describe() -> dict[str, Any]` — returns analyzer name, version, and active configuration. Used by the bench report.

### Evaluation Package

`evaluation/annotations.py`:

- `load_salami(path: Path) -> SectionTimeline` — parses SALAMI's `parsed/textfile{1,2}_uppercase.txt` (or `_functions.txt`) format: each line is `start_seconds\tlabel`; the section ends at the next line's start. Maps labels to neutral letters via deterministic first-seen-letter mapping; preserves repeated labels (e.g., two `verse` lines both map to `A`).
- `load_isophonics(path: Path) -> SectionTimeline` — parses Isophonics `.lab` files: each line is `start_seconds end_seconds label`. Same letter remapping.
- `load(path: Path, format: Literal["salami", "isophonics"]) -> SectionTimeline` — dispatcher.
- Returns the existing `SectionTimeline` so the scorer can treat reference and prediction symmetrically. Confidence values on reference timelines are set to `1.0`.

`evaluation/scorer.py`:

```python
@dataclass(frozen=True)
class BenchScore:
    boundary_f_05: float
    boundary_p_05: float
    boundary_r_05: float
    boundary_f_3: float
    boundary_p_3: float
    boundary_r_3: float
    pairwise_f: float
    pairwise_p: float
    pairwise_r: float


def score(reference: SectionTimeline, predicted: SectionTimeline) -> BenchScore:
    """Score a predicted timeline against a reference using mir_eval."""

@dataclass(frozen=True)
class CorpusScore:
    track_count: int
    boundary_f_05: float
    boundary_f_3: float
    pairwise_f: float


def score_corpus(scores: Iterable[BenchScore]) -> CorpusScore:
    """Mean each field over the corpus."""
```

Backed by `mir_eval.segment.detection` (with `window=0.5` and `window=3.0`) and `mir_eval.segment.pairwise`. No reinvention.

`evaluation/corpus.py`:

- `Track(id: str, audio_path: Path, annotation_path: Path, format: Literal["salami", "isophonics"])`
- `load_manifest(path: Path) -> list[Track]` — reads a TOML manifest with `[[tracks]]` entries.
- `iter_tracks(manifest_path: Path) -> Iterator[Track]` — yields tracks whose audio + annotation files both exist, logging a warning for skipped tracks.

Example manifest:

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

### `songslice bench` CLI

```powershell
songslice bench --manifest .\bench_manifest.toml --analyzer hybrid_local --report .\bench-report.json
```

Options:

- `--manifest PATH` (required) — path to the TOML manifest.
- `--analyzer NAME` (default `hybrid_local`) — analyzer name; for v1 only `hybrid_local` is registered.
- `--report PATH` (optional) — write the full report as JSON.
- `--min-section-seconds`, `--max-sections` — forwarded to `AnalyzerConfig`.

Stdout format:

```text
track_id              bF@0.5  bF@3   pairF
SALAMI_10             0.42    0.71   0.58
isophonics_let_it_be  0.55    0.78   0.64
...
mean                  0.48    0.74   0.61
```

Exit code 0 if any tracks scored successfully, exit code 1 if all tracks were skipped or all analyses failed.

`mir_eval` is added to `[project.optional-dependencies].dev` rather than runtime deps, because bench is a developer workflow.

### `HybridLocalAnalyzer` Rewrite

The new pipeline runs in this order:

**1. HPSS and feature extraction.**

- `audio_harmonic, audio_percussive = librosa.effects.hpss(audio)`.
- `chroma = librosa.feature.chroma_cens(y=audio_harmonic, sr=sr, hop_length=hop_length)` — median-filtered chroma is much more stable for harmonic similarity than `chroma_stft`.
- `mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13, hop_length=hop_length)[1:]` — drop coefficient 0.
- Two streams are kept separate; not concatenated.

**2. Beat-synchronous aggregation.**

- `tempo, beat_frames = librosa.beat.beat_track(y=audio_percussive, sr=sr, hop_length=hop_length)`.
- If `beat_frames.size >= 8` and `use_beat_sync` is True:
  - `chroma_beat = librosa.util.sync(chroma, beat_frames, aggregate=np.median)`
  - `mfcc_beat = librosa.util.sync(mfcc, beat_frames, aggregate=np.median)`
  - `frame_times` derived from `librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length)`.
- Otherwise fall back to fixed-hop frames. `estimated_tempo_bpm` is set to `None` and `snapped_to_beat` is `False` for every section.

**3. Self-similarity matrices.**

- `R_harmonic = librosa.segment.recurrence_matrix(chroma_beat, mode="affinity", sym=True)`.
- `R_timbral  = librosa.segment.recurrence_matrix(mfcc_beat, mode="affinity", sym=True)`.
- `R = (R_harmonic + R_timbral) / 2`.

**4. Foote checkerboard novelty for boundaries.**

- Build a Gaussian-tapered checkerboard kernel of half-width `checkerboard_half_beats` (default 16).
- Convolve the kernel along the diagonal of `R` to produce a 1-D novelty curve.
- Peak-pick with a minimum-distance constraint of `min_section_seconds`, keep top `max_sections - 1` peaks by novelty value.
- If the audio is shorter than `min_section_seconds * 1.5`, return a single-section timeline.

**5. Downbeat-aware snapping.**

- When beat tracking succeeded, estimate downbeats by assuming 4-beat bars: every fourth beat starting from beat 0. (Real downbeat tracking via `madmom` is out of scope for this spec.)
- For each detected boundary, snap to the nearest beat whose index differs by at most `boundary_snap_beats` beats (default 2 — i.e. a window of ±2 beats around the candidate). Record `snapped_to_beat = True` on the resulting section; `False` if no beat lies within the window, and `None` if beat tracking failed entirely.

**6. Laplacian spectral clustering for grouping.**

Implements the McFee and Ellis 2014 method:

- Build a path-enhanced affinity matrix from `R` plus a locally-connected path graph.
- Compute the normalized graph Laplacian.
- Take the first `k` eigenvectors as a segment embedding.
- Sweep `k` from 2 to `min(max_groups, n_segments)` and pick the value with the best silhouette score on the segment embeddings.
- Run k-means on the chosen embedding to assign cluster IDs.
- Map cluster IDs to letters A, B, C, ... in order of first occurrence.

**7. Confidence values.**

- `boundary_confidence` = `novelty_peak_height / max(novelty)`, clipped to `[0.1, 1.0]`.
- `group_confidence` = silhouette score of the segment in its assigned cluster, rescaled from `[-1, 1]` to `[0, 1]`.
- `overall_confidence` = mean of per-section `(boundary_confidence + group_confidence) / 2`, clipped to `[0, 1]`.

## Data Model

`Section` gains one optional field:

```python
snapped_to_beat: bool | None = None
```

`SectionTimeline` gains one optional field:

```python
estimated_tempo_bpm: float | None = None
```

Both default to `None`. Both serialize through `to_dict()` only when set, so existing JSON consumers (web UI, downstream tools) see the same schema unless beat-sync ran successfully. CSV adds a `snapped_to_beat` column whose values are `true`, `false`, or empty string.

## Error Handling

- Beat tracking returns 0 beats or NaN tempo → log a warning, fall back to the fixed-hop path, set `estimated_tempo_bpm = None` and every section's `snapped_to_beat = False`.
- HPSS on near-silent audio (harmonic component is all zeros) → skip HPSS for that file, feed the original to feature extraction. Pipeline still completes.
- Spectral clustering when `n_segments < 2` → skip clustering, emit a single-section timeline (existing degenerate path).
- Bench: missing audio file → skip the track with `WARNING: skipping <id>: audio not found at <path>`, continue corpus.
- Bench: malformed manifest entry → fail fast at load time with a precise key/line error.
- Bench: all tracks skipped or all analyses raised → exit code 1.

The existing "ambiguous audio still produces a valid timeline" requirement from the original SongSlice spec is preserved by the beat-sync fallback and the single-section degenerate path.

## Testing

Automated tests:

- `test_evaluation_annotations.py` — round-trip a tiny SALAMI file and a tiny Isophonics file through their loaders, assert the returned `SectionTimeline` matches a hand-built expected timeline. Include a malformed-line case that raises `ValueError`.
- `test_evaluation_scorer.py` — feed identical timelines, assert all F-scores equal `1.0`; feed a timeline shifted by `0.6 s`, assert F@0.5 s drops and F@3 s stays high; feed random predictions, assert F-scores near `0.0`.
- `test_evaluation_corpus.py` — load a manifest with one valid track and one whose audio path does not exist, assert `iter_tracks` yields only the valid one and emits a warning for the other.
- `test_hybrid_analyzer.py` — keep existing tests (short audio, repeated-section grouping). Add `test_hybrid_analyzer_beats_baseline_on_fixture` that runs the analyzer on `tests/fixtures/bench/synth_aba.wav`, scores against `synth_aba.lab`, asserts boundary F@3 s ≥ 0.5. Add a test that beat-tracking failure on a 1-second clip does not crash and produces a valid timeline with `estimated_tempo_bpm is None`.

Committed fixture (`tests/fixtures/bench/`):

- `synth_aba.wav` — synthetic concatenation of four sine-wave sections in an A B A B pattern (each ~2 s).
- `synth_aba.lab` — hand-written Isophonics-style annotation.

Manual verification:

- After the work lands, run `songslice bench --manifest <user_manifest>.toml` against a small set of real annotated tracks. Confirm per-track numbers and structure summaries are plausible. Real SALAMI numbers are expected once the user points the bench at a real annotation dump.

## Implementation Notes

Library choices:

- Continue using `librosa` for HPSS, beat tracking, feature extraction, `segment.recurrence_matrix`, and the Laplacian-segmentation building blocks.
- Use `scikit-learn`'s `KMeans` and `silhouette_score` for clustering and `k` selection (already in deps).
- Add `mir_eval` as a dev dependency for the scorer.
- Add no other runtime dependencies. `madmom`-based downbeat tracking is intentionally deferred.

The rewrite of `hybrid_local.py` is a from-scratch rewrite, not an incremental refactor — every helper function changes shape. Tests rewrite alongside.
