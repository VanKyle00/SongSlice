# Spectral-clustering section grouping (A1)

**Date:** 2026-06-17
**Status:** Approved design, ready for implementation planning
**Scope:** Section grouping / labeling only. Boundary detection is untouched.

## Motivation

`HybridLocalAnalyzer` currently groups detected segments into labels (`A`, `B`,
`C`, …) with a greedy two-axis agglomerative merge gated by two hand-tuned
thresholds (`harmonic_similarity_threshold`, `timbral_similarity_threshold`).
This is brittle: the README's own Limitations note "repeated sections wrongly
given different labels" and the fix is "lower the thresholds," i.e. the user
tunes per track.

The ISMIR 2024 paper *"Using Pairwise Link Prediction and Graph Attention
Networks for Music Structure Analysis"* (Buisson, McFee & Essid) frames grouping
as a graph-partitioning / MinCut problem. That is the differentiable, learned
descendant of the classical method it cites: McFee & Ellis, *"Analyzing song
structure with spectral clustering,"* ISMIR 2014. We adopt the **classical**
spectral-clustering grouping — same family, no trained model, no new heavy
dependency — to remove the threshold brittleness while preserving the tool's
local/DSP identity.

This spec covers grouping only. A learned-model upgrade (the paper itself) is
recorded as future work, not built here.

## Goals

- Replace threshold-based grouping with spectral clustering on the existing
  segment-level affinity.
- Preserve the tested two-axis "both axes must agree to merge" behavior.
- Choose the number of label groups automatically (eigengap), with one optional
  override knob, capped by `max_groups`.
- No new install footprint; stay within numpy / scipy / librosa / scikit-learn
  (scikit-learn is already required transitively by librosa).

## Non-goals

- No change to boundary detection (Foote novelty + vocal-change re-ranking +
  beat snapping stay as-is).
- No change to the intro heuristic or adjacent-duplicate merge logic.
- No learned model. No new analyzer. No frame-level clustering (approach A2 was
  considered and rejected: the frame recurrence matrix averages the two axes
  rather than producting them, so it would not preserve two-axis discrimination
  without extra rework, for no win at our segment counts).

## Algorithm

Implemented inside `HybridLocalAnalyzer`, replacing the body of
`_group_segments`. Inputs are the existing per-axis segment similarity matrices
`harm_sim`, `timb_sim` (each `n x n`, values in `[-1, 1]`), where `n` is the
number of detected segments.

1. `harm_pos = clip(harm_sim, 0, 1)`, `timb_pos = clip(timb_sim, 0, 1)`,
   `W = harm_pos * timb_pos`. `W` is the affinity matrix and is exactly the
   existing `combined`. The element-wise product is high only when **both**
   axes are similar, which preserves the two-axis discrimination.
2. Degree `d_i = sum_j W[i, j]`, `D = diag(d)`. Normalized symmetric Laplacian
   `L = I - D^{-1/2} W D^{-1/2}`. Guard against zero-degree rows
   (`d_i -> max(d_i, eps)`).
3. Eigen-decompose `L` with `numpy.linalg.eigh` (symmetric) → ascending
   eigenvalues `lambda_1 <= lambda_2 <= ...` and eigenvectors.
4. Choose `k`:
   - `k_max = min(max_groups, n)`.
   - If `n_label_groups` is set: `k = clamp(n_label_groups, 1, k_max)`.
   - Else (auto): eigengap heuristic — `k = 1 + argmax_i (lambda_{i+1} -
     lambda_i)` for `i in [1, k_max - 1]`. This is the index of the largest gap
     among the smallest `k_max` eigenvalues.
5. Embedding: take the first `k` eigenvectors as an `n x k` matrix, row-normalize
   (L2; guard zero rows), and run `sklearn.cluster.KMeans(n_clusters=k,
   random_state=0, n_init=10)` → a cluster id per segment. Fixed `random_state`
   and `n_init` make labels deterministic (required for tests).
6. Convert cluster ids → `groups` (list of member-index lists) and return
   `(groups, W)`. The return signature is unchanged, so `_assign_labels`
   (temporal-order letter assignment + per-segment group confidence) is
   unchanged. Confidence keeps its current formulas, now computed on `W`
   (which is the old `combined`).

### Degenerate / small-n handling

- `n <= 1`: a single group `[[0]]` (or empty input handled by the existing
  `_assign_labels` `n < 2` early return; the new code path is only reached for
  `n >= 2`).
- `n == 2`: the eigengap is undefined for two points. Decide with a single fixed
  internal affinity cutoff `_GROUP_AFFINITY_FLOOR = 0.5`: one group if
  `W[0, 1] >= floor`, else two. This constant is internal, not a user knob.
- Downstream `_merge_adjacent_duplicates` continues to run, so any adjacent
  same-label segments collapse regardless of how clustering labeled them.

## Config and CLI changes

### `AnalyzerConfig` (`analyzers/base.py`)

- Remove fields `harmonic_similarity_threshold`, `timbral_similarity_threshold`
  and their `__post_init__` validation.
- Add `n_label_groups: int | None = None`. Validation: if not `None`, must be
  `>= 1` (raise `ValueError("n_label_groups must be at least 1")`). Runtime
  clamping to `<= max_groups` and `<= n` happens in the analyzer, not in config.
- `max_groups` unchanged (default 8, still the cap).
- Update `describe()` in `hybrid_local.py`: drop the two threshold keys, add
  `n_label_groups`.

### CLI (`cli.py`) and call chain

- `analyze` command: remove `--harm-threshold` and `--timb-threshold`; add
  `--label-groups` (optional `int`, default `None`).
- Thread the rename through `pipeline.analyze_file(...)` and `api.py`
  (the web app) — both currently pass `harmonic_similarity_threshold` /
  `timbral_similarity_threshold`. Exact call sites to be confirmed during
  planning; both are in the blast radius.
- `bench` command already constructs `AnalyzerConfig` without thresholds; no
  change needed beyond it no longer being able to pass removed fields.

This is an intentional breaking change to the public CLI surface (the repo is
public). It is acceptable per the design decision to prefer a clean surface over
backward compatibility for these two flags.

## Dependencies

- No `pyproject.toml` change. `scikit-learn>=1.4` is **already** an explicit
  dependency (`pyproject.toml`), so importing `sklearn.cluster.KMeans` adds no
  new install footprint. The Laplacian eigendecomposition uses `numpy`
  (already imported in `hybrid_local.py`).

## README and attribution

1. Rewrite "How it works" step 6 (Section grouping) to describe the product
   affinity + spectral clustering + eigengap `k` selection.
2. Update the Tuning section: remove threshold-tuning advice; document
   `--label-groups` (force a specific number of label groups; default auto).
3. Update the CLI flag table: remove the two threshold rows, add `--label-groups`.
4. Credit the grouping method in-code and in the README:
   - McFee & Ellis, *"Analyzing song structure with spectral clustering,"*
     ISMIR 2014 — the technique implemented here. A short citing comment goes
     above the new grouping code in `hybrid_local.py`.
5. Add a "Future work" section to the README suggesting a learned-model upgrade,
   crediting the paper:
   - Buisson, McFee & Essid, *"Using Pairwise Link Prediction and Graph
     Attention Networks for Music Structure Analysis,"* ISMIR 2024
     (code: `github.com/morgan76/LinkSeg`). Note it is strongest at
     grouping/labeling (not boundaries), runs locally (<330K params), and would
     slot in behind the existing `Analyzer` protocol as an optional analyzer.

## Testing and success criteria

### Regression bar (must remain green, unchanged)

- `test_hybrid_analyzer_splits_same_pitch_different_timbre`
- `test_hybrid_analyzer_splits_same_timbre_different_pitch`
- `test_hybrid_analyzer_groups_repeated_synthetic_sections`
- `test_hybrid_analyzer_merges_adjacent_duplicate_labels`
- `test_hybrid_analyzer_labels_instrumental_opener_as_intro`
- `test_hybrid_analyzer_does_not_label_vocal_opener_as_intro`

These encode the behaviors the change must not break (two-axis discrimination,
repeat grouping, adjacent merge, intro labeling).

### Tests to update for the new config surface

- `test_hybrid_analyzer_describe_returns_name_and_config` — assert
  `n_label_groups` instead of the two threshold keys.
- `test_analyzer_config_rejects_invalid_values` — drop the threshold cases, add
  an `n_label_groups = 0` rejection case.
- `test_analyzer_config_accepts_new_defaults` — reflect the new defaults
  (`n_label_groups is None`).

### New tests

- ABAB synthetic → exactly 2 label groups, with the two A segments co-grouped
  and the two B segments co-grouped.
- `n_label_groups` override forces `k` (e.g. force 1 → all same label; force a
  value > sensible auto → capped by `max_groups`/`n`).
- Determinism: identical input → identical labels across repeated runs.
- The `n == 2` cutoff path (one group vs two).

### Qualitative validation (no annotated corpus available)

- No dev-only switch is added to the codebase (that would mean keeping the old
  grouper alive, contradicting the clean removal). Instead, **capture baseline
  output before implementation**: run `songslice analyze` on one or more
  user-supplied tracks on the current `master` and save the printed structure
  string, then re-run after the change and compare. This leaves no cruft and
  needs a real audio file the user supplies at execution time.

### Definition of done

- Updated test suite passes (`python -m pytest tests/`).
- `songslice analyze <file>` runs end-to-end on a real audio file and prints a
  structure string, with no new package install required.
- README updated (steps 6 + Tuning + flag table + Future work + attribution).

## Files in the blast radius

Confirmed by grepping every reference to the threshold names:

- `src/songslice/analyzers/hybrid_local.py` — new `_group_segments`, `describe()`, citing comment, `KMeans` import, `_GROUP_AFFINITY_FLOOR` constant.
- `src/songslice/analyzers/base.py` — `AnalyzerConfig` fields + validation.
- `src/songslice/cli.py` — `analyze` flags + `analyze_file` call.
- `src/songslice/pipeline.py` — `analyze_file` parameters.
- `README.md` — How it works, Tuning, flags, Future work, attribution.
- `tests/test_hybrid_analyzer.py` — update config/describe tests + add spectral tests.

**Not** in the blast radius (verified):

- `src/songslice/api.py` — `create_job` never passes the thresholds; it forwards
  only `min_section_seconds`/`max_sections`, so removing the threshold params
  from `analyze_file` leaves it unaffected (web app uses the auto default).
- `pyproject.toml` — `scikit-learn>=1.4` already declared.
</content>
</invoke>
