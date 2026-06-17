# Spectral-Clustering Section Grouping Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `HybridLocalAnalyzer`'s threshold-based section grouping with normalized-cut spectral clustering on the existing two-axis affinity, with the number of label groups chosen automatically (eigengap) or forced by one new knob.

**Architecture:** Boundary detection is untouched. Only the labeling stage changes: the per-axis segment similarity matrices are combined by element-wise product (`W = max(harm,0) * max(timb,0)`), and segments are partitioned by spectral clustering of `W`'s normalized Laplacian. The two threshold config fields/CLI flags are removed and replaced by `n_label_groups` / `--label-groups`.

**Tech Stack:** Python 3.11+, numpy (`numpy.linalg.eigh`), scikit-learn (`sklearn.cluster.KMeans`), librosa (unchanged), typer (CLI), pytest.

## Global Constraints

- Python `>=3.11`; libraries already declared in `pyproject.toml`.
- **No `pyproject.toml` change** — `scikit-learn>=1.4` is already a declared dependency.
- Boundary detection, beat snapping, intro labeling, and adjacent-duplicate merge logic must remain unchanged in behavior.
- Preserve two-axis "both axes must agree to merge" discrimination (use the element-wise product affinity).
- Spectral labels must be deterministic: `KMeans(n_clusters=k, random_state=0, n_init=10)`.
- `_group_segments` keeps its signature `(harm_sim, timb_sim) -> (groups: list[list[int]], combined: np.ndarray)` so `_assign_labels` is unchanged.
- The number of groups is capped by `min(config.max_groups, n_segments)`.
- Attribution: credit McFee & Ellis (ISMIR 2014) for the grouping method; add a README "Future work" note crediting Buisson, McFee & Essid (ISMIR 2024, `github.com/morgan76/LinkSeg`).

---

## Pre-flight (optional, requires a real audio file)

If a real audio track is available, capture baseline labels on the current branch tip **before** Task 1, for later qualitative comparison (Task 4):

```bash
songslice analyze /path/to/song.wav --out ./_baseline_exports
# Note the printed "Detected structure: ..." line.
```

If no audio file is available, skip — the test suite is the hard correctness bar.

---

### Task 1: Spectral-clustering grouping + `n_label_groups` config field (additive)

Adds the new grouping behavior and the new config field. Leaves the old threshold fields in place (removed in Task 2) so the suite stays green between tasks.

**Files:**
- Modify: `src/songslice/analyzers/base.py` (add `n_label_groups` field + validation)
- Modify: `src/songslice/analyzers/hybrid_local.py` (import `KMeans`, add `_GROUP_AFFINITY_FLOOR`, replace `_group_segments` body)
- Test: `tests/test_hybrid_analyzer.py` (new unit tests for `_group_segments`)

**Interfaces:**
- Consumes: `AnalyzerConfig.max_sections`, `AnalyzerConfig.max_groups` (existing).
- Produces: `AnalyzerConfig.n_label_groups: int | None` (default `None`); `HybridLocalAnalyzer._group_segments(harm_sim, timb_sim) -> tuple[list[list[int]], np.ndarray]` (same signature, new spectral implementation); module constant `_GROUP_AFFINITY_FLOOR: float = 0.5`.

- [ ] **Step 1: Add the `n_label_groups` field to `AnalyzerConfig`**

In `src/songslice/analyzers/base.py`, add the field after `max_groups` and validate it in `__post_init__`. Do **not** remove the threshold fields yet.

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
    harmonic_similarity_threshold: float = 0.5
    timbral_similarity_threshold: float = 0.5
    n_label_groups: int | None = None
```

Add to the end of `__post_init__`:

```python
        if self.n_label_groups is not None and self.n_label_groups < 1:
            raise ValueError("n_label_groups must be at least 1")
```

- [ ] **Step 2: Write the failing unit tests for `_group_segments`**

Append to `tests/test_hybrid_analyzer.py`:

```python
def _grouping_analyzer(**kwargs) -> HybridLocalAnalyzer:
    return HybridLocalAnalyzer(AnalyzerConfig(min_section_seconds=1.0, **kwargs))


def _block_affinity() -> np.ndarray:
    # 4 segments: {0,2} mutually similar, {1,3} mutually similar, cross-pairs not.
    return np.array(
        [
            [1.0, 0.0, 0.9, 0.0],
            [0.0, 1.0, 0.0, 0.9],
            [0.9, 0.0, 1.0, 0.0],
            [0.0, 0.9, 0.0, 1.0],
        ]
    )


def test_group_segments_splits_two_clusters():
    analyzer = _grouping_analyzer(max_groups=8)
    affinity = _block_affinity()

    groups, _ = analyzer._group_segments(affinity, affinity.copy())

    assert sorted(sorted(g) for g in groups) == [[0, 2], [1, 3]]


def test_group_segments_honors_n_label_groups_override():
    analyzer = _grouping_analyzer(max_groups=8, n_label_groups=1)
    affinity = _block_affinity()

    groups, _ = analyzer._group_segments(affinity, affinity.copy())

    assert len(groups) == 1
    assert sorted(groups[0]) == [0, 1, 2, 3]


def test_group_segments_is_deterministic():
    analyzer = _grouping_analyzer(max_groups=8)
    rng = np.random.default_rng(0)
    base = rng.random((6, 6))
    sym = np.clip((base + base.T) / 2.0, 0.0, 1.0)
    np.fill_diagonal(sym, 1.0)

    groups_a, _ = analyzer._group_segments(sym, sym.copy())
    groups_b, _ = analyzer._group_segments(sym, sym.copy())

    assert [sorted(g) for g in groups_a] == [sorted(g) for g in groups_b]


def test_group_segments_two_segment_floor():
    analyzer = _grouping_analyzer(max_groups=8)
    high = np.array([[1.0, 0.8], [0.8, 1.0]])
    low = np.array([[1.0, 0.2], [0.2, 1.0]])

    groups_high, _ = analyzer._group_segments(high, high.copy())
    groups_low, _ = analyzer._group_segments(low, low.copy())

    assert sorted(sorted(g) for g in groups_high) == [[0, 1]]
    assert sorted(sorted(g) for g in groups_low) == [[0], [1]]
```

- [ ] **Step 3: Run the new tests to verify they fail**

Run: `python -m pytest tests/test_hybrid_analyzer.py::test_group_segments_honors_n_label_groups_override tests/test_hybrid_analyzer.py::test_group_segments_two_segment_floor -v`
Expected: FAIL — the current threshold-based `_group_segments` ignores `n_label_groups` (override returns 2 groups, not 1) and uses thresholds rather than the 0.5 floor.

- [ ] **Step 4: Replace `_group_segments` with the spectral implementation**

In `src/songslice/analyzers/hybrid_local.py`, add the import near the top (with the other imports):

```python
from sklearn.cluster import KMeans
```

Add a module-level constant just below the `logger = logging.getLogger(__name__)` line:

```python
# Affinity at or above this is treated as "same group" in the 2-segment case,
# where the eigengap heuristic is undefined.
_GROUP_AFFINITY_FLOOR = 0.5
```

Replace the **entire** `_group_segments` method body (the docstring and greedy-merge loops) with:

```python
    def _group_segments(
        self,
        harm_sim: np.ndarray,
        timb_sim: np.ndarray,
    ) -> tuple[list[list[int]], np.ndarray]:
        """Group segments by spectral clustering of the two-axis affinity.

        The affinity ``W = max(harm, 0) * max(timb, 0)`` is high only when BOTH
        the harmonic and timbral axes agree, which preserves the two-axis
        discrimination. Segments are partitioned by normalized-cut spectral
        clustering of ``W`` (McFee & Ellis, "Analyzing song structure with
        spectral clustering", ISMIR 2014). The number of groups is taken from
        the Laplacian eigengap unless ``config.n_label_groups`` forces it, and
        is capped by ``min(max_groups, n)``.
        """
        n = harm_sim.shape[0]
        harm_pos = np.clip(harm_sim, 0.0, 1.0)
        timb_pos = np.clip(timb_sim, 0.0, 1.0)
        combined = harm_pos * timb_pos

        if n <= 1:
            return [[i] for i in range(n)], combined

        k_max = min(self.config.max_groups, n)
        override = self.config.n_label_groups

        if n == 2:
            if override is not None:
                k = int(np.clip(override, 1, k_max))
                groups = [[0, 1]] if k == 1 else [[0], [1]]
            elif combined[0, 1] >= _GROUP_AFFINITY_FLOOR:
                groups = [[0, 1]]
            else:
                groups = [[0], [1]]
            return groups, combined

        # Symmetric normalized Laplacian L = I - D^{-1/2} W D^{-1/2}.
        weights = combined.copy()
        np.fill_diagonal(weights, 0.0)
        degree = np.maximum(weights.sum(axis=1), 1e-10)
        d_inv_sqrt = 1.0 / np.sqrt(degree)
        laplacian = np.eye(n) - (d_inv_sqrt[:, None] * weights * d_inv_sqrt[None, :])
        eigenvalues, eigenvectors = np.linalg.eigh(laplacian)

        if override is not None:
            k = int(np.clip(override, 1, k_max))
        else:
            gaps = np.diff(eigenvalues[:k_max])
            k = int(np.argmax(gaps)) + 1 if gaps.size else 1
            k = max(1, min(k, k_max))

        if k <= 1:
            return [list(range(n))], combined
        if k >= n:
            return [[i] for i in range(n)], combined

        embedding = eigenvectors[:, :k]
        norms = np.linalg.norm(embedding, axis=1, keepdims=True)
        embedding = embedding / np.maximum(norms, 1e-10)
        cluster_ids = KMeans(n_clusters=k, random_state=0, n_init=10).fit_predict(embedding)

        groups_by_id: dict[int, list[int]] = {}
        for seg_index, cluster_id in enumerate(cluster_ids):
            groups_by_id.setdefault(int(cluster_id), []).append(seg_index)
        return [groups_by_id[cid] for cid in sorted(groups_by_id)], combined
```

- [ ] **Step 5: Run the new tests to verify they pass**

Run: `python -m pytest tests/test_hybrid_analyzer.py -k group_segments -v`
Expected: PASS (all four `test_group_segments_*` tests).

- [ ] **Step 6: Run the full suite to confirm no regression**

Run: `python -m pytest tests/ -v`
Expected: PASS. The two-axis discrimination tests (`..._splits_same_pitch_different_timbre`, `..._splits_same_timbre_different_pitch`), repeat grouping, adjacent-merge, and both intro tests must remain green.

- [ ] **Step 7: Commit**

```bash
git add src/songslice/analyzers/base.py src/songslice/analyzers/hybrid_local.py tests/test_hybrid_analyzer.py
git commit -m "feat: spectral-clustering section grouping with eigengap k selection"
```

---

### Task 2: Remove the threshold surface; plumb `--label-groups`

Removes the now-unused threshold config fields and CLI flags, and wires the new `n_label_groups` knob through the call chain.

**Files:**
- Modify: `src/songslice/analyzers/base.py` (remove threshold fields + validation)
- Modify: `src/songslice/analyzers/hybrid_local.py` (`describe()` keys)
- Modify: `src/songslice/pipeline.py` (`analyze_file` params)
- Modify: `src/songslice/cli.py` (`analyze` flags + call)
- Test: `tests/test_hybrid_analyzer.py` (update config/describe tests)

**Interfaces:**
- Consumes: `AnalyzerConfig.n_label_groups` (from Task 1).
- Produces: `analyze_file(..., n_label_groups: int | None = None)`; CLI flag `--label-groups` (optional int); `describe()["config"]["n_label_groups"]`.

- [ ] **Step 1: Update the config/describe tests to the new surface**

In `tests/test_hybrid_analyzer.py`:

Replace the two threshold asserts in `test_hybrid_analyzer_describe_returns_name_and_config`:

```python
    assert description["config"]["min_section_seconds"] == 4.0
    assert description["config"]["max_sections"] == 10
    assert description["config"]["n_label_groups"] is None
```

In `test_analyzer_config_rejects_invalid_values`, remove the three threshold parametrize cases (`harmonic_similarity_threshold` x2, `timbral_similarity_threshold` x1) and add:

```python
        ({"n_label_groups": 0}, "n_label_groups must be at least 1"),
```

In `test_analyzer_config_accepts_new_defaults`, add:

```python
    assert config.n_label_groups is None
```

- [ ] **Step 2: Run the updated tests to verify they fail**

Run: `python -m pytest tests/test_hybrid_analyzer.py -k "describe or config_accepts or config_rejects" -v`
Expected: FAIL — `describe()` still returns the threshold keys and `AnalyzerConfig` still has them.

- [ ] **Step 3a: Remove threshold fields from `AnalyzerConfig`**

In `src/songslice/analyzers/base.py`, delete the two field lines:

```python
    harmonic_similarity_threshold: float = 0.5
    timbral_similarity_threshold: float = 0.5
```

and delete their validation block in `__post_init__`:

```python
        if not 0.0 < self.harmonic_similarity_threshold <= 1.0:
            raise ValueError("harmonic_similarity_threshold must be in (0, 1]")
        if not 0.0 < self.timbral_similarity_threshold <= 1.0:
            raise ValueError("timbral_similarity_threshold must be in (0, 1]")
```

- [ ] **Step 3b: Update `describe()` in `hybrid_local.py`**

Replace the two threshold entries in the `describe()` config dict:

```python
                "harmonic_similarity_threshold": self.config.harmonic_similarity_threshold,
                "timbral_similarity_threshold": self.config.timbral_similarity_threshold,
```

with:

```python
                "n_label_groups": self.config.n_label_groups,
```

- [ ] **Step 3c: Update `analyze_file` in `pipeline.py`**

Replace the threshold parameters and the `AnalyzerConfig` construction:

```python
def analyze_file(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    target_sr: int = 22050,
    min_section_seconds: float = 8.0,
    max_sections: int = 16,
    n_label_groups: int | None = None,
) -> AnalysisResult:
    source_path = Path(input_path)
    output_path = Path(output_dir)
    audio, sr = load_audio(source_path, target_sr=target_sr)
    analyzer = HybridLocalAnalyzer(
        AnalyzerConfig(
            min_section_seconds=min_section_seconds,
            max_sections=max_sections,
            n_label_groups=n_label_groups,
        )
    )
    timeline = analyzer.analyze(audio, sr, source_path.name)
    timeline = export_slices(audio, sr, timeline, output_path)
    timeline_path, csv_path = write_metadata(timeline, output_path)
    return AnalysisResult(timeline, output_path, timeline_path, csv_path)
```

- [ ] **Step 3d: Update the `analyze` command in `cli.py`**

Replace the `harm_threshold` / `timb_threshold` typer options with a single `label_groups` option, and update the `analyze_file(...)` call. The new option block (replacing lines for both thresholds):

```python
    label_groups: int | None = typer.Option(
        None,
        "--label-groups",
        min=1,
        help="Force the number of section label groups. Default auto-selects via the affinity eigengap.",
    ),
```

Update the call:

```python
    result = analyze_file(
        input_file,
        out,
        min_section_seconds=min_section_seconds,
        max_sections=max_sections,
        n_label_groups=label_groups,
    )
```

- [ ] **Step 4: Run the updated tests to verify they pass**

Run: `python -m pytest tests/test_hybrid_analyzer.py -k "describe or config_accepts or config_rejects" -v`
Expected: PASS.

- [ ] **Step 5: Run the full suite**

Run: `python -m pytest tests/ -v`
Expected: PASS (includes `tests/test_cli.py`, `tests/test_pipeline.py`, `tests/test_api.py`, which call the entry points without the removed flags).

- [ ] **Step 6: Smoke-test the CLI help**

Run: `songslice analyze --help`
Expected: shows `--label-groups`, and no `--harm-threshold` / `--timb-threshold`.

- [ ] **Step 7: Commit**

```bash
git add src/songslice/analyzers/base.py src/songslice/analyzers/hybrid_local.py src/songslice/pipeline.py src/songslice/cli.py tests/test_hybrid_analyzer.py
git commit -m "refactor: replace harm/timb thresholds with --label-groups knob"
```

---

### Task 3: README — how-it-works, tuning, flags, future work, attribution

**Files:**
- Modify: `README.md`

**Interfaces:** none (documentation only).

- [ ] **Step 1: Rewrite "How it works" step 6**

Replace the current step 6 block:

```markdown
6. **Section grouping.** Each segment gets two feature blocks:
   - **Harmonic** (chroma mean + std, 24 dims)
   - **Timbral** (MFCC + RMS + centroid means and stds, 28 dims)

   Pairwise Pearson correlation between segments on each axis. Two-axis
   average-linkage agglomerative grouping: groups merge only when their
   cross-group mean correlation passes BOTH axis thresholds. `max_groups`
   caps the result.
```

with:

```markdown
6. **Section grouping.** Each segment gets two feature blocks:
   - **Harmonic** (chroma mean + std, 24 dims)
   - **Timbral** (MFCC + RMS + centroid means and stds, 28 dims)

   Pairwise Pearson correlation on each axis yields a harmonic and a timbral
   affinity. Their element-wise product — high only when BOTH axes agree —
   is the affinity for **spectral clustering**: segments are partitioned by
   normalized-cut clustering of the affinity's Laplacian, with the number of
   label groups taken from the eigengap (capped internally at 8). Pass
   `--label-groups N` to force a specific count. This follows McFee & Ellis,
   "Analyzing song structure with spectral clustering" (ISMIR 2014).
```

- [ ] **Step 2: Update the CLI flag table**

Remove these two rows:

```markdown
| `--harm-threshold` | `0.5` | Mean harmonic correlation required to group two segments under the same label. |
| `--timb-threshold` | `0.5` | Same, on the timbral axis. Both must pass. |
```

Add this row:

```markdown
| `--label-groups` | `auto` | Number of distinct section labels. Default auto-selects from the affinity eigengap. |
```

- [ ] **Step 3: Update the Tuning section**

Replace these two bullets:

```markdown
- **Two sections wrongly grouped under the same label?** Raise
  `--harm-threshold` and `--timb-threshold` (try 0.6 or 0.7). Stricter
  "same-as" requirement.
- **Repeated sections wrongly given different labels?** Lower the thresholds
  (try 0.4 / 0.4).
```

with:

```markdown
- **Two sections wrongly grouped under the same label?** Force a finer split:
  set `--label-groups` one higher than the detected label count.
- **Repeated sections wrongly given different labels?** Force a coarser
  grouping: set `--label-groups` one lower.
```

- [ ] **Step 4: Add "Future work" and "Attribution" sections**

Insert before the `## Tests` section:

```markdown
## Future work

The grouping step is classical spectral clustering. A learned model could do
better, especially at distinguishing *functional* sections (verse vs chorus)
rather than only structural similarity. The natural next step is an optional
trained analyzer behind the existing `Analyzer` interface, following:

> Morgan Buisson, Brian McFee, Slim Essid. "Using Pairwise Link Prediction and
> Graph Attention Networks for Music Structure Analysis." ISMIR 2024.
> Code: https://github.com/morgan76/LinkSeg

That method is lightweight (<330K parameters, runs locally) and is strongest at
structural grouping and section labeling — the same axis this release improves
with DSP. Boundary detection would stay with the current novelty-based stage.

## Attribution

- Section grouping uses spectral clustering after Brian McFee and Daniel P. W.
  Ellis, "Analyzing song structure with spectral clustering," ISMIR 2014.
```

- [ ] **Step 5: Commit**

```bash
git add README.md
git commit -m "docs: spectral grouping how-it-works, --label-groups, future-work credit"
```

---

### Task 4: Manual qualitative verification (requires a real audio file)

Not an automated test. Skip if no audio file is available; the suite is the correctness bar.

**Files:** none.

- [ ] **Step 1: Re-run the analyzer on the same track used in Pre-flight**

```bash
songslice analyze /path/to/song.wav --out ./_after_exports
```

- [ ] **Step 2: Compare the structure strings**

Compare the "Detected structure" line against the Pre-flight baseline. Expected: repeated sections group at least as sensibly as before; no obviously-wrong over- or under-merging. Spot-check with `--label-groups N` if the auto count looks off.

- [ ] **Step 3: Clean up scratch output**

```bash
rm -rf ./_baseline_exports ./_after_exports
```

---

## Self-Review

**Spec coverage:**
- Algorithm (product affinity, normalized Laplacian, eigengap `k`, KMeans, n=2 floor, degenerate cases) → Task 1, Step 4. ✓
- `n_label_groups` config field + validation → Task 1, Step 1. ✓
- Remove threshold fields/validation → Task 2, Step 3a. ✓
- `describe()` update → Task 2, Step 3b. ✓
- CLI `--label-groups` + drop threshold flags → Task 2, Step 3d. ✓
- `pipeline.analyze_file` plumbing → Task 2, Step 3c. ✓
- `api.py` unaffected → not a task (verified in spec). ✓
- No `pyproject` change → Global Constraints. ✓
- README how-it-works/tuning/flags/future-work/attribution → Task 3. ✓
- In-code McFee–Ellis citation → Task 1, Step 4 docstring. ✓
- Regression tests stay green → Task 1 Step 6, Task 2 Step 5. ✓
- New spectral tests (split, override, determinism, n=2 floor) → Task 1, Step 2. ✓
- Updated config/describe tests → Task 2, Step 1. ✓
- Qualitative before/after on a real track → Pre-flight + Task 4. ✓

**Placeholder scan:** No TBD/TODO; every code and test step shows complete code; every command shows expected output. ✓

**Type consistency:** `_group_segments(harm_sim, timb_sim) -> (list[list[int]], np.ndarray)` is consistent across Task 1 and its consumer `_assign_labels` (unchanged). `n_label_groups: int | None` is consistent across `AnalyzerConfig`, `analyze_file`, the `--label-groups` option, and `describe()`. ✓
</content>
