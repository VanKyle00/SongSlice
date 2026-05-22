# Accurate Section Slicing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the naive frame-diff novelty + greedy nearest-centroid grouping in `HybridLocalAnalyzer` with a measurement-driven classical structural-segmentation pipeline (HPSS, beat-synchronous features, Foote checkerboard SSM novelty, Laplacian spectral clustering), and add a `songslice bench` command that scores any analyzer against SALAMI/Isophonics ground truth using `mir_eval`.

**Architecture:** A new `evaluation/` package owns annotation parsing, scoring, and corpus iteration. The `Analyzer` Protocol stays unchanged for callers; `AnalyzerConfig` drops two fields and adds five. `hybrid_local.py` is a from-scratch rewrite. Additive optional fields on `Section` and `SectionTimeline` carry beat metadata. The CLI gains one new subcommand. The pipeline, API, and web UI are not touched.

**Tech Stack:** Python 3.11+, librosa (HPSS, beat tracking, SSM, segmentation), scikit-learn (KMeans, silhouette), numpy/scipy, mir_eval (dev-only), tomllib (stdlib), pytest, Typer.

---

## Setup Note (read before starting Task 1)

This work depends on source code that lives on the `songslice-implementation` branch and a design spec that lives on `master`. Before Task 1, the executor must produce a workspace that has both: an isolated worktree based on `songslice-implementation` with the spec commit (`20dc112` or successor on master) cherry-picked. The `superpowers:using-git-worktrees` skill handles worktree creation; the cherry-pick is the only setup step beyond that.

All file paths in this plan are **relative to the project root** (the worktree root), so commands assume the executor's working directory is that root.

---

## File Structure

```text
src/songslice/
  analyzers/
    base.py              # MODIFY: rewrite AnalyzerConfig fields; add Protocol attrs
    hybrid_local.py      # MODIFY: full rewrite of internals; same public surface
  evaluation/            # NEW package
    __init__.py
    annotations.py       # parse SALAMI + Isophonics annotations
    scorer.py            # mir_eval wrapper + BenchScore / CorpusScore dataclasses
    corpus.py            # manifest loader + track iterator
  cli.py                 # MODIFY: add `bench` subcommand
  models.py              # MODIFY: add optional snapped_to_beat / estimated_tempo_bpm
  pipeline.py            # MODIFY: minor — pass new config defaults through
tests/
  test_models.py                  # MODIFY: cover new optional fields
  test_hybrid_analyzer.py         # MODIFY: rewrite for new pipeline + fixture regression
  test_evaluation_annotations.py  # NEW
  test_evaluation_scorer.py       # NEW
  test_evaluation_corpus.py       # NEW
  test_cli.py                     # MODIFY: cover `bench` command
  fixtures/bench/                 # NEW: synthetic ABAB wav + lab annotation
pyproject.toml                    # MODIFY: add mir_eval to [dev]
```

**Responsibilities:**

- `evaluation/annotations.py`: pure parsing — no audio, no mir_eval.
- `evaluation/scorer.py`: pure scoring — input two `SectionTimeline`s, output numbers. No file I/O.
- `evaluation/corpus.py`: file-system + manifest concerns — no audio, no scoring.
- `analyzers/hybrid_local.py`: every helper changes shape; this is a rewrite, not an incremental edit.
- `cli.py`: thin Typer wiring; bench logic lives in the evaluation package.

---

### Task 1: Branch Setup And Dev Dependency

**Files:**
- Modify: `pyproject.toml`

- [ ] **Step 1: Create / enter an isolated worktree based on `songslice-implementation` with the design spec cherry-picked**

The executing skill (`superpowers:using-git-worktrees`) creates an isolated worktree. After it lands you in the worktree root, cherry-pick the spec commit so the source of truth is accessible during implementation:

```powershell
git fetch origin master
git cherry-pick origin/master -- docs/superpowers/specs/2026-05-21-accurate-slicing-design.md
```

If cherry-pick fails because the file already exists, use:

```powershell
git checkout origin/master -- docs/superpowers/specs/2026-05-21-accurate-slicing-design.md
git add docs/superpowers/specs/2026-05-21-accurate-slicing-design.md
git commit -m "chore: bring accurate-slicing spec onto branch"
```

Expected: `docs/superpowers/specs/2026-05-21-accurate-slicing-design.md` exists in the worktree.

- [ ] **Step 2: Add `mir_eval` to dev dependencies**

Replace the `[project.optional-dependencies]` block in `pyproject.toml` so it reads:

```toml
[project.optional-dependencies]
dev = [
  "httpx>=0.27",
  "mir_eval>=0.7",
  "pytest>=8.2"
]
```

- [ ] **Step 3: Install dev deps**

```powershell
python -m pip install -e ".[dev]"
```

Expected: exit code `0`. Verify `mir_eval` imports:

```powershell
python -c "import mir_eval; print(mir_eval.__version__)"
```

Expected: a version string is printed.

- [ ] **Step 4: Run the existing test suite to confirm a clean baseline**

```powershell
python -m pytest -q
```

Expected: all tests PASS. This is the baseline; later tasks deliberately break and rewrite the analyzer/config tests.

- [ ] **Step 5: Commit**

```powershell
git add pyproject.toml
git commit -m "chore: add mir_eval to dev deps"
```

---

### Task 2: Data Model — Optional Beat Metadata

**Files:**
- Modify: `src/songslice/models.py`
- Modify: `tests/test_models.py`

- [ ] **Step 1: Write failing tests for the new optional fields**

Append the following tests to `tests/test_models.py`:

```python
def test_section_serializes_snapped_to_beat_when_set():
    from songslice.models import Section

    snapped = Section(1, "A", 0.0, 2.0, 0.8, 0.7, snapped_to_beat=True)
    not_snapped = Section(2, "B", 2.0, 4.0, 0.8, 0.7)

    assert snapped.to_dict()["snapped_to_beat"] is True
    assert "snapped_to_beat" not in not_snapped.to_dict()


def test_timeline_serializes_estimated_tempo_when_set():
    from songslice.models import Section, SectionTimeline

    sections = [
        Section(1, "A", 0.0, 2.0, 0.8, 0.7),
        Section(2, "B", 2.0, 4.0, 0.8, 0.7),
    ]
    with_tempo = SectionTimeline(
        source_file="song.wav",
        duration_seconds=4.0,
        overall_confidence=0.7,
        sections=sections,
        estimated_tempo_bpm=120.0,
    )
    without_tempo = SectionTimeline(
        source_file="song.wav",
        duration_seconds=4.0,
        overall_confidence=0.7,
        sections=sections,
    )

    assert with_tempo.to_dict()["estimated_tempo_bpm"] == 120.0
    assert "estimated_tempo_bpm" not in without_tempo.to_dict()
```

- [ ] **Step 2: Run model tests to verify the new ones fail**

```powershell
python -m pytest tests/test_models.py -q
```

Expected: the two new tests FAIL with `TypeError: Section.__init__() got an unexpected keyword argument 'snapped_to_beat'` (or similar).

- [ ] **Step 3: Add the optional fields to `Section` and `SectionTimeline`**

Edit `src/songslice/models.py`. Replace the `Section` dataclass with:

```python
@dataclass(frozen=True)
class Section:
    index: int
    label: str
    start_seconds: float
    end_seconds: float
    boundary_confidence: float
    group_confidence: float
    slice_file: str | None = None
    snapped_to_beat: bool | None = None

    @property
    def duration_seconds(self) -> float:
        return round(self.end_seconds - self.start_seconds, 6)

    def with_slice_file(self, slice_file: str) -> "Section":
        return replace(self, slice_file=slice_file)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "index": self.index,
            "label": self.label,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "duration_seconds": self.duration_seconds,
            "boundary_confidence": self.boundary_confidence,
            "group_confidence": self.group_confidence,
            "slice_file": self.slice_file,
        }
        if self.snapped_to_beat is not None:
            payload["snapped_to_beat"] = self.snapped_to_beat
        return payload
```

Replace the `SectionTimeline` dataclass with:

```python
@dataclass(frozen=True)
class SectionTimeline:
    source_file: str
    duration_seconds: float
    overall_confidence: float
    sections: Sequence[Section] = field(default_factory=tuple)
    estimated_tempo_bpm: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "sections", tuple(self.sections))

    @property
    def structure(self) -> str:
        return " ".join(section.label for section in self.sections)

    def validate(self, tolerance_seconds: float = 0.05) -> None:
        _require_finite_seconds("duration_seconds", self.duration_seconds)
        _require_finite_seconds("tolerance_seconds", tolerance_seconds)
        if self.duration_seconds <= 0:
            raise TimelineValidationError("duration_seconds must be positive")
        _require_confidence("overall_confidence", self.overall_confidence)
        if not self.sections:
            raise TimelineValidationError("timeline must contain at least one section")

        previous_end = 0.0
        for expected_index, section in enumerate(self.sections, start=1):
            if section.index != expected_index:
                raise TimelineValidationError("section indexes must be sequential")
            if not section.label:
                raise TimelineValidationError("section labels must be non-empty")
            _require_finite_seconds("start_seconds", section.start_seconds)
            _require_finite_seconds("end_seconds", section.end_seconds)
            if section.start_seconds < 0:
                raise TimelineValidationError("section starts before track start")
            if section.end_seconds > self.duration_seconds:
                raise TimelineValidationError("section ends after track duration")
            if section.end_seconds <= section.start_seconds:
                raise TimelineValidationError("section duration must be positive")
            _require_confidence("boundary_confidence", section.boundary_confidence)
            _require_confidence("group_confidence", section.group_confidence)

            delta = section.start_seconds - previous_end
            if delta > tolerance_seconds:
                raise TimelineValidationError("timeline contains a gap")
            if delta < -tolerance_seconds:
                raise TimelineValidationError("timeline sections overlap")
            previous_end = section.end_seconds

        if abs(previous_end - self.duration_seconds) > tolerance_seconds:
            raise TimelineValidationError("timeline does not cover full track")

    def with_sections(self, sections: Sequence[Section]) -> "SectionTimeline":
        return replace(self, sections=sections)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "source_file": self.source_file,
            "duration_seconds": self.duration_seconds,
            "overall_confidence": self.overall_confidence,
            "structure": self.structure,
            "sections": [section.to_dict() for section in self.sections],
        }
        if self.estimated_tempo_bpm is not None:
            payload["estimated_tempo_bpm"] = self.estimated_tempo_bpm
        return payload
```

- [ ] **Step 4: Run model tests**

```powershell
python -m pytest tests/test_models.py -q
```

Expected: all tests PASS.

- [ ] **Step 5: Run the full suite to confirm no regressions outside the analyzer**

```powershell
python -m pytest -q
```

Expected: all tests still PASS (the analyzer code does not yet use the new fields, so nothing else changes).

- [ ] **Step 6: Commit**

```powershell
git add src/songslice/models.py tests/test_models.py
git commit -m "feat: add optional beat metadata fields to section models"
```

---

### Task 3: AnalyzerConfig And Protocol Refactor

**Files:**
- Modify: `src/songslice/analyzers/base.py`
- Modify: `tests/test_hybrid_analyzer.py`

This task removes `novelty_percentile` / `similarity_threshold` and adds the fields the new pipeline needs. The existing `HybridLocalAnalyzer` will break on import after Step 3 — that's intentional and gets fixed in Task 8.

- [ ] **Step 1: Replace the failing config-validation parametrize with one covering the new fields**

In `tests/test_hybrid_analyzer.py`, replace the existing `test_analyzer_config_rejects_invalid_values` with:

```python
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"min_section_seconds": 0.0}, "min_section_seconds must be greater than 0"),
        ({"max_sections": 0}, "max_sections must be at least 1"),
        ({"hop_length": 0}, "hop_length must be greater than 0"),
        ({"checkerboard_half_beats": 0}, "checkerboard_half_beats must be at least 1"),
        ({"boundary_snap_beats": -1}, "boundary_snap_beats must be non-negative"),
        ({"max_groups": 1}, "max_groups must be at least 2"),
    ],
)
def test_analyzer_config_rejects_invalid_values(kwargs, message):
    with pytest.raises(ValueError, match=message):
        AnalyzerConfig(**kwargs)


def test_analyzer_config_accepts_new_defaults():
    config = AnalyzerConfig()
    assert config.use_beat_sync is True
    assert config.checkerboard_half_beats == 16
    assert config.boundary_snap_beats == 2
    assert config.max_groups == 8
```

Also remove the `novelty_percentile=55.0, similarity_threshold=0.84,` lines from `test_hybrid_analyzer_groups_repeated_synthetic_sections` — leave only the existing `min_section_seconds=1.0, max_sections=8` arguments.

- [ ] **Step 2: Run analyzer tests to confirm config tests fail**

```powershell
python -m pytest tests/test_hybrid_analyzer.py::test_analyzer_config_rejects_invalid_values tests/test_hybrid_analyzer.py::test_analyzer_config_accepts_new_defaults -q
```

Expected: the new parametrize cases for `checkerboard_half_beats`, `boundary_snap_beats`, `max_groups` FAIL with `unexpected keyword argument`. `test_analyzer_config_accepts_new_defaults` FAILS with `AttributeError`.

- [ ] **Step 3: Rewrite `base.py`**

Replace the contents of `src/songslice/analyzers/base.py` with:

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from songslice.models import SectionTimeline


@dataclass(frozen=True)
class AnalyzerConfig:
    min_section_seconds: float = 8.0
    max_sections: int = 16
    hop_length: int = 512
    use_beat_sync: bool = True
    checkerboard_half_beats: int = 16
    boundary_snap_beats: int = 2
    max_groups: int = 8

    def __post_init__(self) -> None:
        if not self.min_section_seconds > 0:
            raise ValueError("min_section_seconds must be greater than 0")
        if not self.max_sections >= 1:
            raise ValueError("max_sections must be at least 1")
        if not self.hop_length > 0:
            raise ValueError("hop_length must be greater than 0")
        if not self.checkerboard_half_beats >= 1:
            raise ValueError("checkerboard_half_beats must be at least 1")
        if self.boundary_snap_beats < 0:
            raise ValueError("boundary_snap_beats must be non-negative")
        if not self.max_groups >= 2:
            raise ValueError("max_groups must be at least 2")


class Analyzer(Protocol):
    name: str
    supports_beat_sync: bool

    def analyze(self, audio: np.ndarray, sr: int, source_file: str) -> SectionTimeline:
        ...

    def describe(self) -> dict[str, Any]:
        ...
```

- [ ] **Step 4: Run the config tests**

```powershell
python -m pytest tests/test_hybrid_analyzer.py::test_analyzer_config_rejects_invalid_values tests/test_hybrid_analyzer.py::test_analyzer_config_accepts_new_defaults -q
```

Expected: PASS.

Note: the other tests in `test_hybrid_analyzer.py` will now fail because `hybrid_local.py` still references the removed fields. That is expected — Task 8 rewrites that file. Do not try to fix it now.

- [ ] **Step 5: Commit**

```powershell
git add src/songslice/analyzers/base.py tests/test_hybrid_analyzer.py
git commit -m "refactor: rework AnalyzerConfig fields for new pipeline"
```

---

### Task 4: Evaluation — Annotation Loaders

**Files:**
- Create: `src/songslice/evaluation/__init__.py`
- Create: `src/songslice/evaluation/annotations.py`
- Create: `tests/test_evaluation_annotations.py`

- [ ] **Step 1: Write failing annotation tests**

Create `tests/test_evaluation_annotations.py`:

```python
from __future__ import annotations

from pathlib import Path

import pytest

from songslice.evaluation.annotations import load, load_isophonics, load_salami


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_load_salami_parses_uppercase_textfile(tmp_path):
    contents = "0.0\tA\n4.5\tB\n9.0\tA\n13.5\tEnd\n"
    path = _write(tmp_path / "textfile1_uppercase.txt", contents)

    timeline = load_salami(path)

    assert timeline.source_file == path.name
    labels = [section.label for section in timeline.sections]
    starts = [section.start_seconds for section in timeline.sections]
    ends = [section.end_seconds for section in timeline.sections]
    assert labels == ["A", "B", "A"]
    assert starts == [0.0, 4.5, 9.0]
    assert ends == [4.5, 9.0, 13.5]
    assert timeline.duration_seconds == 13.5


def test_load_salami_maps_repeated_named_labels_to_same_letter(tmp_path):
    contents = "0.0\tverse\n8.0\tchorus\n16.0\tverse\n24.0\tEnd\n"
    path = _write(tmp_path / "textfile1.txt", contents)

    timeline = load_salami(path)

    labels = [section.label for section in timeline.sections]
    assert labels == ["A", "B", "A"]


def test_load_isophonics_parses_triples(tmp_path):
    contents = "0.0 4.5 verse\n4.5 9.0 chorus\n9.0 13.5 verse\n"
    path = _write(tmp_path / "song.lab", contents)

    timeline = load_isophonics(path)

    labels = [section.label for section in timeline.sections]
    durations = [section.duration_seconds for section in timeline.sections]
    assert labels == ["A", "B", "A"]
    assert durations == [4.5, 4.5, 4.5]


def test_load_dispatches_on_format(tmp_path):
    salami_path = _write(tmp_path / "s.txt", "0.0\tA\n2.0\tEnd\n")
    iso_path = _write(tmp_path / "i.lab", "0.0 2.0 verse\n")

    salami = load(salami_path, format="salami")
    iso = load(iso_path, format="isophonics")

    assert salami.structure == "A"
    assert iso.structure == "A"


def test_load_salami_raises_on_malformed_line(tmp_path):
    contents = "0.0\tA\nthis-is-not-valid\n4.0\tEnd\n"
    path = _write(tmp_path / "bad.txt", contents)

    with pytest.raises(ValueError, match="malformed"):
        load_salami(path)
```

- [ ] **Step 2: Run annotation tests to verify they fail**

```powershell
python -m pytest tests/test_evaluation_annotations.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'songslice.evaluation'`.

- [ ] **Step 3: Create the evaluation package init**

Create `src/songslice/evaluation/__init__.py`:

```python
"""Evaluation utilities for SongSlice: annotation loading, scoring, corpus iteration."""
```

- [ ] **Step 4: Implement annotation loaders**

Create `src/songslice/evaluation/annotations.py`:

```python
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Literal

from songslice.models import Section, SectionTimeline


AnnotationFormat = Literal["salami", "isophonics"]


def _remap_to_letters(raw_labels: Iterable[str]) -> list[str]:
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    mapping: dict[str, str] = {}
    output: list[str] = []
    for raw in raw_labels:
        key = raw.strip().lower()
        if key not in mapping:
            if len(mapping) < len(alphabet):
                mapping[key] = alphabet[len(mapping)]
            else:
                mapping[key] = f"Z{len(mapping) - len(alphabet) + 1}"
        output.append(mapping[key])
    return output


def _build_timeline(
    source_file: str,
    starts: list[float],
    ends: list[float],
    raw_labels: list[str],
) -> SectionTimeline:
    if not raw_labels:
        raise ValueError("annotation file contains no sections")
    letters = _remap_to_letters(raw_labels)
    sections = [
        Section(
            index=index,
            label=label,
            start_seconds=start,
            end_seconds=end,
            boundary_confidence=1.0,
            group_confidence=1.0,
        )
        for index, (label, start, end) in enumerate(zip(letters, starts, ends), start=1)
    ]
    duration = ends[-1] if ends else 0.0
    return SectionTimeline(
        source_file=source_file,
        duration_seconds=duration,
        overall_confidence=1.0,
        sections=sections,
    )


def load_salami(path: str | Path) -> SectionTimeline:
    source = Path(path)
    lines = [line.strip() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    starts: list[float] = []
    raw_labels: list[str] = []
    for line_number, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"malformed line {line_number} in {source.name}: {line!r}")
        try:
            start = float(parts[0])
        except ValueError as exc:
            raise ValueError(f"malformed line {line_number} in {source.name}: {line!r}") from exc
        label = " ".join(parts[1:])
        starts.append(start)
        raw_labels.append(label)

    if len(starts) < 2:
        raise ValueError(
            f"{source.name} must contain at least two lines "
            "(boundary points plus a trailing end-of-track marker)"
        )

    # Sections are (start[i], start[i+1], label[i]) for i in [0, len-1).
    # SALAMI's last line is treated as the end-of-track marker (its label is dropped).
    section_starts = starts[:-1]
    section_ends = starts[1:]
    section_labels = raw_labels[:-1]

    return _build_timeline(source.name, section_starts, section_ends, section_labels)


def load_isophonics(path: str | Path) -> SectionTimeline:
    source = Path(path)
    lines = [line.strip() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    starts: list[float] = []
    ends: list[float] = []
    raw_labels: list[str] = []
    for line_number, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) < 3:
            raise ValueError(f"malformed line {line_number} in {source.name}: {line!r}")
        try:
            start = float(parts[0])
            end = float(parts[1])
        except ValueError as exc:
            raise ValueError(f"malformed line {line_number} in {source.name}: {line!r}") from exc
        starts.append(start)
        ends.append(end)
        raw_labels.append(" ".join(parts[2:]))

    return _build_timeline(source.name, starts, ends, raw_labels)


def load(path: str | Path, format: AnnotationFormat) -> SectionTimeline:
    if format == "salami":
        return load_salami(path)
    if format == "isophonics":
        return load_isophonics(path)
    raise ValueError(f"unknown annotation format: {format!r}")
```

- [ ] **Step 5: Run annotation tests**

```powershell
python -m pytest tests/test_evaluation_annotations.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

```powershell
git add src/songslice/evaluation/__init__.py src/songslice/evaluation/annotations.py tests/test_evaluation_annotations.py
git commit -m "feat: add SALAMI and Isophonics annotation loaders"
```

---

### Task 5: Evaluation — Scorer

**Files:**
- Create: `src/songslice/evaluation/scorer.py`
- Create: `tests/test_evaluation_scorer.py`

- [ ] **Step 1: Write failing scorer tests**

Create `tests/test_evaluation_scorer.py`:

```python
from __future__ import annotations

import numpy as np

from songslice.evaluation.scorer import BenchScore, CorpusScore, score, score_corpus
from songslice.models import Section, SectionTimeline


def _timeline(sections: list[tuple[int, str, float, float]], duration: float) -> SectionTimeline:
    built = [
        Section(index, label, start, end, 1.0, 1.0)
        for index, label, start, end in sections
    ]
    return SectionTimeline(
        source_file="t.wav",
        duration_seconds=duration,
        overall_confidence=1.0,
        sections=built,
    )


def test_identical_timelines_score_perfectly():
    timeline = _timeline(
        [(1, "A", 0.0, 4.0), (2, "B", 4.0, 8.0), (3, "A", 8.0, 12.0)],
        duration=12.0,
    )

    result = score(timeline, timeline)

    assert isinstance(result, BenchScore)
    assert result.boundary_f_05 == 1.0
    assert result.boundary_f_3 == 1.0
    assert result.pairwise_f == 1.0


def test_small_shift_keeps_3s_window_high_drops_0_5s_window():
    reference = _timeline(
        [(1, "A", 0.0, 4.0), (2, "B", 4.0, 8.0), (3, "A", 8.0, 12.0)],
        duration=12.0,
    )
    shifted = _timeline(
        [(1, "A", 0.0, 4.6), (2, "B", 4.6, 8.6), (3, "A", 8.6, 12.0)],
        duration=12.0,
    )

    result = score(reference, shifted)

    assert result.boundary_f_3 >= 0.9
    assert result.boundary_f_05 < 0.9


def test_random_predictions_score_low():
    rng = np.random.default_rng(0)
    reference = _timeline(
        [(1, "A", 0.0, 4.0), (2, "B", 4.0, 8.0), (3, "A", 8.0, 12.0)],
        duration=12.0,
    )
    random_boundaries = sorted(rng.uniform(0.0, 12.0, size=2).tolist())
    predicted = _timeline(
        [
            (1, "X", 0.0, random_boundaries[0]),
            (2, "Y", random_boundaries[0], random_boundaries[1]),
            (3, "Z", random_boundaries[1], 12.0),
        ],
        duration=12.0,
    )

    result = score(reference, predicted)

    assert result.boundary_f_05 < 0.5


def test_score_corpus_means_each_field():
    a = BenchScore(0.5, 0.5, 0.5, 0.7, 0.7, 0.7, 0.6, 0.6, 0.6)
    b = BenchScore(0.7, 0.7, 0.7, 0.9, 0.9, 0.9, 0.8, 0.8, 0.8)

    corpus = score_corpus([a, b])

    assert isinstance(corpus, CorpusScore)
    assert corpus.track_count == 2
    assert corpus.boundary_f_05 == 0.6
    assert corpus.boundary_f_3 == 0.8
    assert corpus.pairwise_f == 0.7


def test_score_corpus_handles_empty_iterable():
    corpus = score_corpus([])
    assert corpus.track_count == 0
    assert corpus.boundary_f_05 == 0.0
    assert corpus.boundary_f_3 == 0.0
    assert corpus.pairwise_f == 0.0
```

- [ ] **Step 2: Run scorer tests to verify they fail**

```powershell
python -m pytest tests/test_evaluation_scorer.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'songslice.evaluation.scorer'`.

- [ ] **Step 3: Implement the scorer**

Create `src/songslice/evaluation/scorer.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import mir_eval
import numpy as np

from songslice.models import SectionTimeline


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


@dataclass(frozen=True)
class CorpusScore:
    track_count: int
    boundary_f_05: float
    boundary_f_3: float
    pairwise_f: float


def _intervals_and_labels(timeline: SectionTimeline) -> tuple[np.ndarray, list[str]]:
    intervals = np.array(
        [[section.start_seconds, section.end_seconds] for section in timeline.sections],
        dtype=float,
    )
    labels = [section.label for section in timeline.sections]
    return intervals, labels


def score(reference: SectionTimeline, predicted: SectionTimeline) -> BenchScore:
    ref_intervals, ref_labels = _intervals_and_labels(reference)
    est_intervals, est_labels = _intervals_and_labels(predicted)

    precision_05, recall_05, f_05 = mir_eval.segment.detection(
        ref_intervals, est_intervals, window=0.5, trim=True
    )
    precision_3, recall_3, f_3 = mir_eval.segment.detection(
        ref_intervals, est_intervals, window=3.0, trim=True
    )
    pairwise_p, pairwise_r, pairwise_f = mir_eval.segment.pairwise(
        ref_intervals, ref_labels, est_intervals, est_labels
    )

    return BenchScore(
        boundary_f_05=float(f_05),
        boundary_p_05=float(precision_05),
        boundary_r_05=float(recall_05),
        boundary_f_3=float(f_3),
        boundary_p_3=float(precision_3),
        boundary_r_3=float(recall_3),
        pairwise_f=float(pairwise_f),
        pairwise_p=float(pairwise_p),
        pairwise_r=float(pairwise_r),
    )


def score_corpus(scores: Iterable[BenchScore]) -> CorpusScore:
    materialized = list(scores)
    if not materialized:
        return CorpusScore(track_count=0, boundary_f_05=0.0, boundary_f_3=0.0, pairwise_f=0.0)
    n = len(materialized)
    return CorpusScore(
        track_count=n,
        boundary_f_05=sum(s.boundary_f_05 for s in materialized) / n,
        boundary_f_3=sum(s.boundary_f_3 for s in materialized) / n,
        pairwise_f=sum(s.pairwise_f for s in materialized) / n,
    )
```

- [ ] **Step 4: Run scorer tests**

```powershell
python -m pytest tests/test_evaluation_scorer.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add src/songslice/evaluation/scorer.py tests/test_evaluation_scorer.py
git commit -m "feat: add mir_eval-backed bench scorer"
```

---

### Task 6: Evaluation — Corpus And Manifest

**Files:**
- Create: `src/songslice/evaluation/corpus.py`
- Create: `tests/test_evaluation_corpus.py`

- [ ] **Step 1: Write failing corpus tests**

Create `tests/test_evaluation_corpus.py`:

```python
from __future__ import annotations

from pathlib import Path

import pytest

from songslice.evaluation.corpus import Track, iter_tracks, load_manifest


def _write_manifest(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def test_load_manifest_parses_all_tracks(tmp_path):
    audio_a = tmp_path / "a.wav"
    annot_a = tmp_path / "a.lab"
    audio_a.write_bytes(b"")
    annot_a.write_text("0.0 2.0 verse\n", encoding="utf-8")
    manifest = _write_manifest(
        tmp_path / "m.toml",
        f"""
[[tracks]]
id = "track-a"
audio = "{audio_a.as_posix()}"
annotations = "{annot_a.as_posix()}"
format = "isophonics"
""",
    )

    tracks = load_manifest(manifest)

    assert tracks == [
        Track(
            id="track-a",
            audio_path=audio_a,
            annotation_path=annot_a,
            format="isophonics",
        )
    ]


def test_load_manifest_rejects_missing_keys(tmp_path):
    manifest = _write_manifest(
        tmp_path / "m.toml",
        """
[[tracks]]
id = "track-a"
audio = "x.wav"
""",
    )

    with pytest.raises(ValueError, match="annotations"):
        load_manifest(manifest)


def test_load_manifest_rejects_unknown_format(tmp_path):
    manifest = _write_manifest(
        tmp_path / "m.toml",
        """
[[tracks]]
id = "track-a"
audio = "x.wav"
annotations = "x.lab"
format = "mystery"
""",
    )

    with pytest.raises(ValueError, match="format"):
        load_manifest(manifest)


def test_iter_tracks_skips_missing_files_and_warns(tmp_path, caplog):
    present_audio = tmp_path / "ok.wav"
    present_annot = tmp_path / "ok.lab"
    present_audio.write_bytes(b"")
    present_annot.write_text("0.0 2.0 verse\n", encoding="utf-8")
    manifest = _write_manifest(
        tmp_path / "m.toml",
        f"""
[[tracks]]
id = "ok"
audio = "{present_audio.as_posix()}"
annotations = "{present_annot.as_posix()}"
format = "isophonics"

[[tracks]]
id = "missing-audio"
audio = "{(tmp_path / 'nope.wav').as_posix()}"
annotations = "{present_annot.as_posix()}"
format = "isophonics"
""",
    )

    with caplog.at_level("WARNING"):
        seen = list(iter_tracks(manifest))

    ids = [track.id for track in seen]
    assert ids == ["ok"]
    assert any("missing-audio" in message for message in caplog.messages)
```

- [ ] **Step 2: Run corpus tests to verify they fail**

```powershell
python -m pytest tests/test_evaluation_corpus.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'songslice.evaluation.corpus'`.

- [ ] **Step 3: Implement the corpus module**

Create `src/songslice/evaluation/corpus.py`:

```python
from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal

logger = logging.getLogger(__name__)


TrackFormat = Literal["salami", "isophonics"]
_VALID_FORMATS = ("salami", "isophonics")
_REQUIRED_KEYS = ("id", "audio", "annotations", "format")


@dataclass(frozen=True)
class Track:
    id: str
    audio_path: Path
    annotation_path: Path
    format: TrackFormat


def load_manifest(path: str | Path) -> list[Track]:
    manifest_path = Path(path)
    data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    raw_tracks = data.get("tracks", [])
    if not isinstance(raw_tracks, list):
        raise ValueError("manifest must contain a [[tracks]] array")

    tracks: list[Track] = []
    for index, entry in enumerate(raw_tracks):
        for key in _REQUIRED_KEYS:
            if key not in entry:
                raise ValueError(
                    f"track entry #{index + 1} in {manifest_path.name} is missing required key {key!r}"
                )
        fmt = entry["format"]
        if fmt not in _VALID_FORMATS:
            raise ValueError(
                f"track entry #{index + 1} in {manifest_path.name} has unknown format {fmt!r}; "
                f"expected one of {_VALID_FORMATS}"
            )
        tracks.append(
            Track(
                id=str(entry["id"]),
                audio_path=Path(entry["audio"]),
                annotation_path=Path(entry["annotations"]),
                format=fmt,
            )
        )
    return tracks


def iter_tracks(manifest_path: str | Path) -> Iterator[Track]:
    for track in load_manifest(manifest_path):
        if not track.audio_path.is_file():
            logger.warning("skipping %s: audio not found at %s", track.id, track.audio_path)
            continue
        if not track.annotation_path.is_file():
            logger.warning("skipping %s: annotations not found at %s", track.id, track.annotation_path)
            continue
        yield track
```

- [ ] **Step 4: Run corpus tests**

```powershell
python -m pytest tests/test_evaluation_corpus.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add src/songslice/evaluation/corpus.py tests/test_evaluation_corpus.py
git commit -m "feat: add bench manifest loader and track iterator"
```

---

### Task 7: Bench Fixture

**Files:**
- Create: `tests/fixtures/bench/synth_aba.wav`
- Create: `tests/fixtures/bench/synth_aba.lab`

- [ ] **Step 1: Generate the synthetic audio + annotation files**

The fixture is a 4-section A B A B song with each section ~2.0 s long. Run the following one-shot script with PowerShell to materialize both files:

```powershell
@'
from pathlib import Path
import numpy as np
import soundfile as sf

sr = 22050
seconds_per_section = 2.0
samples_per_section = int(seconds_per_section * sr)
t = np.arange(samples_per_section, dtype=np.float32) / sr

# Section A: 220 Hz sine + harmonic
section_a = (0.4 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
# Section B: 330 Hz sine + harmonic, different timbre
section_b = (0.4 * np.sin(2 * np.pi * 330 * t) + 0.2 * np.sin(2 * np.pi * 660 * t)).astype(np.float32)

audio = np.concatenate([section_a, section_b, section_a, section_b])

out_dir = Path("tests/fixtures/bench")
out_dir.mkdir(parents=True, exist_ok=True)
sf.write(out_dir / "synth_aba.wav", audio, sr)

annotations = (
    "0.0 2.0 A\n"
    "2.0 4.0 B\n"
    "4.0 6.0 A\n"
    "6.0 8.0 B\n"
)
(out_dir / "synth_aba.lab").write_text(annotations, encoding="utf-8")
print("wrote", out_dir / "synth_aba.wav", "and", out_dir / "synth_aba.lab")
'@ | python -
```

Expected: prints two paths and both files exist.

- [ ] **Step 2: Sanity-check fixture loads as a timeline**

```powershell
python -c "from songslice.evaluation.annotations import load_isophonics; tl = load_isophonics('tests/fixtures/bench/synth_aba.lab'); print(tl.structure, tl.duration_seconds)"
```

Expected output: `A B A B 8.0`.

- [ ] **Step 3: Commit fixture**

```powershell
git add tests/fixtures/bench/synth_aba.wav tests/fixtures/bench/synth_aba.lab
git commit -m "test: add synthetic ABAB bench fixture"
```

---

### Task 8: Hybrid Local Analyzer Rewrite

**Files:**
- Modify: `src/songslice/analyzers/hybrid_local.py`
- Modify: `tests/test_hybrid_analyzer.py`

This is a from-scratch rewrite. The existing greedy/threshold helpers are deleted; new helpers implement HPSS feature extraction, beat-sync aggregation, SSM construction, Foote checkerboard novelty, downbeat snapping, and Laplacian spectral clustering.

- [ ] **Step 1: Rewrite the analyzer tests for the new behavior**

Replace the entire contents of `tests/test_hybrid_analyzer.py` with:

```python
from __future__ import annotations

import numpy as np
import pytest

from songslice.analyzers.base import AnalyzerConfig
from songslice.analyzers.hybrid_local import HybridLocalAnalyzer
from songslice.evaluation.annotations import load_isophonics
from songslice.evaluation.scorer import score


def _abab_audio(sine_wave, seconds_per_section: float = 1.5) -> np.ndarray:
    section_a_partial = sine_wave(220, seconds_per_section)
    section_b_partial = sine_wave(440, seconds_per_section)
    return np.concatenate([section_a_partial, section_b_partial, section_a_partial, section_b_partial])


def test_hybrid_analyzer_returns_valid_timeline_for_ambiguous_audio(sine_wave):
    audio = sine_wave(220, 3.0)
    analyzer = HybridLocalAnalyzer(AnalyzerConfig(min_section_seconds=1.0, max_sections=6))

    timeline = analyzer.analyze(audio, 22050, "tone.wav")

    timeline.validate(tolerance_seconds=0.15)
    assert timeline.source_file == "tone.wav"
    assert timeline.sections[0].label == "A"
    assert timeline.overall_confidence >= 0.0


def test_hybrid_analyzer_groups_repeated_synthetic_sections(sine_wave):
    audio = _abab_audio(sine_wave, seconds_per_section=1.5)
    analyzer = HybridLocalAnalyzer(
        AnalyzerConfig(min_section_seconds=1.0, max_sections=8, checkerboard_half_beats=4)
    )

    timeline = analyzer.analyze(audio, 22050, "abab.wav")

    timeline.validate(tolerance_seconds=0.2)
    labels = [section.label for section in timeline.sections]
    assert len(timeline.sections) >= 3
    assert labels[0] == "A"
    repeated = labels.count(labels[0])
    assert repeated >= 2


def test_hybrid_analyzer_honors_single_section_limit(sine_wave):
    audio = np.concatenate([sine_wave(220, 1.5), sine_wave(440, 1.5)])
    analyzer = HybridLocalAnalyzer(AnalyzerConfig(min_section_seconds=1.0, max_sections=1))

    timeline = analyzer.analyze(audio, 22050, "single.wav")

    timeline.validate()
    assert timeline.structure == "A"
    assert len(timeline.sections) == 1


def test_hybrid_analyzer_falls_back_to_fixed_hop_on_short_clip(sine_wave):
    audio = sine_wave(220, 1.0)
    analyzer = HybridLocalAnalyzer(AnalyzerConfig(min_section_seconds=0.3, max_sections=4))

    timeline = analyzer.analyze(audio, 22050, "short.wav")

    timeline.validate(tolerance_seconds=0.15)
    assert timeline.estimated_tempo_bpm is None
    assert all(section.snapped_to_beat is None for section in timeline.sections)


def test_hybrid_analyzer_describe_returns_name_and_config():
    analyzer = HybridLocalAnalyzer(AnalyzerConfig(min_section_seconds=4.0, max_sections=10))

    description = analyzer.describe()

    assert description["name"] == "hybrid_local"
    assert description["supports_beat_sync"] is True
    assert description["config"]["min_section_seconds"] == 4.0
    assert description["config"]["max_sections"] == 10


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"min_section_seconds": 0.0}, "min_section_seconds must be greater than 0"),
        ({"max_sections": 0}, "max_sections must be at least 1"),
        ({"hop_length": 0}, "hop_length must be greater than 0"),
        ({"checkerboard_half_beats": 0}, "checkerboard_half_beats must be at least 1"),
        ({"boundary_snap_beats": -1}, "boundary_snap_beats must be non-negative"),
        ({"max_groups": 1}, "max_groups must be at least 2"),
    ],
)
def test_analyzer_config_rejects_invalid_values(kwargs, message):
    with pytest.raises(ValueError, match=message):
        AnalyzerConfig(**kwargs)


def test_analyzer_config_accepts_new_defaults():
    config = AnalyzerConfig()
    assert config.use_beat_sync is True
    assert config.checkerboard_half_beats == 16
    assert config.boundary_snap_beats == 2
    assert config.max_groups == 8


@pytest.mark.parametrize(
    ("audio", "sr", "message"),
    [
        (np.array([0.0], dtype=np.float32), 0, "sample rate must be positive"),
        (np.array([[0.0]], dtype=np.float32), 22050, "audio must be a 1-dimensional array"),
        (np.array([], dtype=np.float32), 22050, "audio must contain at least one sample"),
        (np.array([0.0, np.nan], dtype=np.float32), 22050, "audio samples must be finite"),
        (np.array([0.0, np.inf], dtype=np.float32), 22050, "audio samples must be finite"),
    ],
)
def test_hybrid_analyzer_rejects_invalid_audio_inputs(audio, sr, message):
    analyzer = HybridLocalAnalyzer(AnalyzerConfig(min_section_seconds=1.0))

    with pytest.raises(ValueError, match=message):
        analyzer.analyze(audio, sr, "invalid.wav")


def test_hybrid_analyzer_beats_baseline_on_fixture():
    import soundfile as sf

    audio, sr = sf.read("tests/fixtures/bench/synth_aba.wav", dtype="float32")
    reference = load_isophonics("tests/fixtures/bench/synth_aba.lab")
    analyzer = HybridLocalAnalyzer(
        AnalyzerConfig(min_section_seconds=1.0, max_sections=8, checkerboard_half_beats=4)
    )

    predicted = analyzer.analyze(audio, int(sr), "synth_aba.wav")

    result = score(reference, predicted)
    assert result.boundary_f_3 >= 0.5
```

- [ ] **Step 2: Run analyzer tests to verify all fail in the expected way**

```powershell
python -m pytest tests/test_hybrid_analyzer.py -q
```

Expected: every non-config test FAILs because `hybrid_local.py` still implements the old pipeline (it now also fails to import since `novelty_percentile`/`similarity_threshold` were removed from `AnalyzerConfig` in Task 3).

- [ ] **Step 3: Rewrite `hybrid_local.py`**

Replace the entire contents of `src/songslice/analyzers/hybrid_local.py` with:

```python
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import librosa
import numpy as np
from scipy.signal import find_peaks
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples

from songslice.analyzers.base import AnalyzerConfig
from songslice.models import Section, SectionTimeline


logger = logging.getLogger(__name__)


def _letter(index: int) -> str:
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if index < len(alphabet):
        return alphabet[index]
    return f"Z{index - len(alphabet) + 1}"


@dataclass(frozen=True)
class _BeatContext:
    use_beat_sync: bool
    tempo_bpm: float | None
    beat_frames: np.ndarray  # frame indices into the hop-rate features
    beat_times: np.ndarray   # seconds


@dataclass(frozen=True)
class _Features:
    chroma_beat: np.ndarray
    mfcc_beat: np.ndarray
    frame_times: np.ndarray  # seconds, length n_frames
    beat: _BeatContext


class HybridLocalAnalyzer:
    name = "hybrid_local"
    supports_beat_sync = True

    def __init__(self, config: AnalyzerConfig | None = None) -> None:
        self.config = config or AnalyzerConfig()

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "supports_beat_sync": self.supports_beat_sync,
            "config": {
                "min_section_seconds": self.config.min_section_seconds,
                "max_sections": self.config.max_sections,
                "hop_length": self.config.hop_length,
                "use_beat_sync": self.config.use_beat_sync,
                "checkerboard_half_beats": self.config.checkerboard_half_beats,
                "boundary_snap_beats": self.config.boundary_snap_beats,
                "max_groups": self.config.max_groups,
            },
        }

    def analyze(self, audio: np.ndarray, sr: int, source_file: str) -> SectionTimeline:
        self._validate_inputs(audio, sr)
        duration = len(audio) / sr

        if self.config.max_sections == 1 or duration <= self.config.min_section_seconds * 1.5:
            return self._single_section_timeline(source_file, duration)

        features = self._extract_features(audio, sr)
        boundaries, boundary_confidences = self._detect_boundaries(features, duration)
        boundaries, snapped_flags = self._snap_to_beats(boundaries, features.beat, duration)
        sections = self._build_sections(
            features=features,
            boundaries=boundaries,
            snapped_flags=snapped_flags,
            boundary_confidences=boundary_confidences,
            duration=duration,
        )

        confidence_values = [
            (section.boundary_confidence + section.group_confidence) / 2 for section in sections
        ]
        overall_confidence = float(np.clip(np.mean(confidence_values), 0.0, 1.0))
        timeline = SectionTimeline(
            source_file=source_file,
            duration_seconds=round(duration, 6),
            overall_confidence=round(overall_confidence, 4),
            sections=sections,
            estimated_tempo_bpm=features.beat.tempo_bpm,
        )
        timeline.validate(tolerance_seconds=0.2)
        return timeline

    def _validate_inputs(self, audio: np.ndarray, sr: int) -> None:
        if not sr > 0:
            raise ValueError("sample rate must be positive")
        if audio.ndim != 1:
            raise ValueError("audio must be a 1-dimensional array")
        if len(audio) == 0:
            raise ValueError("audio must contain at least one sample")
        if not np.all(np.isfinite(audio)):
            raise ValueError("audio samples must be finite")

    def _single_section_timeline(self, source_file: str, duration: float) -> SectionTimeline:
        section = Section(
            index=1,
            label="A",
            start_seconds=0.0,
            end_seconds=round(duration, 6),
            boundary_confidence=0.7,
            group_confidence=0.7,
            snapped_to_beat=None,
        )
        timeline = SectionTimeline(
            source_file=source_file,
            duration_seconds=round(duration, 6),
            overall_confidence=0.7,
            sections=[section],
        )
        timeline.validate()
        return timeline

    def _extract_features(self, audio: np.ndarray, sr: int) -> _Features:
        hop = self.config.hop_length

        try:
            harmonic, percussive = librosa.effects.hpss(audio)
        except Exception as exc:
            logger.warning("HPSS failed (%s); using raw signal", exc)
            harmonic = audio
            percussive = audio

        if not np.any(np.abs(harmonic) > 1e-6):
            harmonic = audio

        chroma = librosa.feature.chroma_cens(y=harmonic, sr=sr, hop_length=hop)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13, hop_length=hop)[1:]

        beat = self._track_beats(percussive, sr, hop, n_frames=mfcc.shape[1])

        if beat.use_beat_sync:
            chroma_beat = librosa.util.sync(chroma, beat.beat_frames, aggregate=np.median)
            mfcc_beat = librosa.util.sync(mfcc, beat.beat_frames, aggregate=np.median)
            # librosa.util.sync with pad=True (the default) emits one column per segment
            # between [0, beat_frames[0], beat_frames[1], ..., beat_frames[-1], n_frames].
            # frame_times are the midpoints of those segments.
            boundary_frames = np.concatenate(
                ([0], beat.beat_frames, [mfcc.shape[1]])
            ).astype(int)
            boundary_times = librosa.frames_to_time(boundary_frames, sr=sr, hop_length=hop)
            frame_times = (boundary_times[:-1] + boundary_times[1:]) / 2.0
            if frame_times.shape[0] != chroma_beat.shape[1]:
                # Defensive: librosa version differences. Truncate to whichever is shorter.
                n = min(frame_times.shape[0], chroma_beat.shape[1], mfcc_beat.shape[1])
                frame_times = frame_times[:n]
                chroma_beat = chroma_beat[:, :n]
                mfcc_beat = mfcc_beat[:, :n]
        else:
            chroma_beat = chroma
            mfcc_beat = mfcc
            frame_times = librosa.frames_to_time(np.arange(mfcc.shape[1]), sr=sr, hop_length=hop)

        return _Features(
            chroma_beat=chroma_beat,
            mfcc_beat=mfcc_beat,
            frame_times=frame_times,
            beat=beat,
        )

    def _track_beats(self, percussive: np.ndarray, sr: int, hop: int, n_frames: int) -> _BeatContext:
        if not self.config.use_beat_sync:
            return _BeatContext(
                use_beat_sync=False,
                tempo_bpm=None,
                beat_frames=np.array([], dtype=int),
                beat_times=np.array([], dtype=float),
            )
        try:
            tempo, beat_frames = librosa.beat.beat_track(
                y=percussive, sr=sr, hop_length=hop, units="frames"
            )
        except Exception as exc:
            logger.warning("beat tracking failed (%s); falling back to fixed-hop", exc)
            return _BeatContext(
                use_beat_sync=False,
                tempo_bpm=None,
                beat_frames=np.array([], dtype=int),
                beat_times=np.array([], dtype=float),
            )

        tempo_value = float(np.atleast_1d(tempo)[0]) if tempo is not None else float("nan")
        if not np.isfinite(tempo_value) or beat_frames.size < 8:
            return _BeatContext(
                use_beat_sync=False,
                tempo_bpm=None,
                beat_frames=np.array([], dtype=int),
                beat_times=np.array([], dtype=float),
            )

        beat_frames = beat_frames[beat_frames < n_frames]
        if beat_frames.size < 8:
            return _BeatContext(
                use_beat_sync=False,
                tempo_bpm=None,
                beat_frames=np.array([], dtype=int),
                beat_times=np.array([], dtype=float),
            )

        beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)
        return _BeatContext(
            use_beat_sync=True,
            tempo_bpm=round(tempo_value, 2),
            beat_frames=beat_frames,
            beat_times=beat_times,
        )

    def _detect_boundaries(
        self, features: _Features, duration: float
    ) -> tuple[list[float], dict[float, float]]:
        n_frames = features.chroma_beat.shape[1]
        if n_frames < 4:
            return [0.0, duration], {0.0: 0.6, duration: 0.6}

        R_harm = librosa.segment.recurrence_matrix(
            features.chroma_beat, mode="affinity", sym=True
        )
        R_timb = librosa.segment.recurrence_matrix(
            features.mfcc_beat, mode="affinity", sym=True
        )
        R = (R_harm + R_timb) / 2.0

        half = max(1, min(self.config.checkerboard_half_beats, n_frames // 2))
        kernel = self._checkerboard_kernel(half)
        novelty = self._diagonal_correlation(R, kernel)

        if novelty.size == 0 or float(np.max(novelty)) <= 0.0:
            return [0.0, duration], {0.0: 0.6, duration: 0.6}

        min_distance_frames = max(
            1,
            int(round(self.config.min_section_seconds / max(np.median(np.diff(features.frame_times)), 1e-3))),
        )
        peak_indexes, _ = find_peaks(novelty, distance=min_distance_frames)
        peak_indexes = [idx for idx in peak_indexes if 0 < idx < n_frames - 1]
        ranked = sorted(peak_indexes, key=lambda idx: novelty[idx], reverse=True)

        selected_times: list[float] = []
        for idx in ranked:
            time = float(features.frame_times[idx])
            if time < self.config.min_section_seconds or duration - time < self.config.min_section_seconds:
                continue
            selected_times.append(time)
            if len(selected_times) >= self.config.max_sections - 1:
                break

        if not selected_times and duration >= self.config.min_section_seconds * 2:
            selected_times = [duration / 2]

        max_novelty = float(np.max(novelty))
        confidences: dict[float, float] = {0.0: 0.7, duration: 0.7}
        for time in selected_times:
            idx = int(np.argmin(np.abs(features.frame_times - time)))
            confidences[time] = float(np.clip(novelty[idx] / max(max_novelty, 1e-6), 0.1, 1.0))

        return [0.0, *sorted(selected_times), duration], confidences

    def _checkerboard_kernel(self, half: int) -> np.ndarray:
        size = 2 * half
        sign = np.ones((size, size), dtype=float)
        sign[:half, half:] = -1.0
        sign[half:, :half] = -1.0
        sigma = half / 2.0
        axis = np.arange(-half, half) + 0.5
        gauss_1d = np.exp(-(axis ** 2) / (2 * sigma ** 2))
        gauss_2d = np.outer(gauss_1d, gauss_1d)
        kernel = sign * gauss_2d
        return kernel

    def _diagonal_correlation(self, R: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        n_frames = R.shape[0]
        half = kernel.shape[0] // 2
        novelty = np.zeros(n_frames, dtype=float)
        for center in range(half, n_frames - half):
            window = R[center - half : center + half, center - half : center + half]
            novelty[center] = float(np.sum(window * kernel))
        novelty[novelty < 0] = 0.0
        return novelty

    def _snap_to_beats(
        self, boundaries: list[float], beat: _BeatContext, duration: float
    ) -> tuple[list[float], dict[float, bool | None]]:
        beat_tracked = beat.use_beat_sync and beat.beat_times.size > 0
        default_flag: bool | None = False if beat_tracked else None
        snapped: dict[float, bool | None] = {0.0: default_flag, duration: default_flag}

        if not beat_tracked or self.config.boundary_snap_beats == 0:
            for time in boundaries[1:-1]:
                snapped[time] = default_flag
            return boundaries, snapped

        beat_times = beat.beat_times
        beat_period = float(np.median(np.diff(beat_times))) if beat_times.size > 1 else 0.0
        snap_window_seconds = self.config.boundary_snap_beats * beat_period

        out: list[float] = [0.0]
        for time in boundaries[1:-1]:
            nearest_idx = int(np.argmin(np.abs(beat_times - time)))
            snapped_time = float(beat_times[nearest_idx])
            within_window = abs(snapped_time - time) <= snap_window_seconds
            within_track = (
                self.config.min_section_seconds
                <= snapped_time
                <= duration - self.config.min_section_seconds
            )
            if within_window and within_track:
                out.append(snapped_time)
                snapped[snapped_time] = True
            else:
                out.append(time)
                snapped[time] = False
        out.append(duration)
        unique_sorted = sorted(dict.fromkeys(out))
        return unique_sorted, snapped

    def _segment_vector(
        self, features: np.ndarray, frame_times: np.ndarray, start: float, end: float
    ) -> np.ndarray:
        mask = (frame_times >= start) & (frame_times < end)
        if not np.any(mask):
            nearest = int(np.argmin(np.abs(frame_times - start)))
            return features[:, nearest]
        return features[:, mask].mean(axis=1)

    def _assign_labels(self, segment_vectors: np.ndarray) -> tuple[list[str], list[float]]:
        n_segments = segment_vectors.shape[0]
        if n_segments < 2:
            return ["A"], [0.7]

        # Per-segment cosine-similarity affinity matrix (the segment-level R).
        norms = np.linalg.norm(segment_vectors, axis=1, keepdims=True)
        normalized = segment_vectors / np.maximum(norms, 1e-9)
        affinity = normalized @ normalized.T
        affinity = np.clip(affinity, 0.0, 1.0)
        np.fill_diagonal(affinity, 0.0)

        # Path enhancement: temporally adjacent segments get a small connectivity bonus
        # so the Laplacian respects sequential structure (McFee & Ellis 2014).
        path_bonus = 0.1
        for i in range(n_segments - 1):
            affinity[i, i + 1] = max(affinity[i, i + 1], path_bonus)
            affinity[i + 1, i] = max(affinity[i + 1, i], path_bonus)

        # Normalized graph Laplacian and its eigenvectors.
        from scipy.sparse.csgraph import laplacian

        L = laplacian(affinity, normed=True)
        # eigh sorts eigenvalues ascending; columns of vecs are eigenvectors.
        _, vecs = np.linalg.eigh(L)

        max_k = min(self.config.max_groups, n_segments)
        best_silhouette = -2.0
        best_labels = np.zeros(n_segments, dtype=int)
        best_per_sample = np.zeros(n_segments, dtype=float)

        for k in range(2, max_k + 1):
            embedding = vecs[:, :k]
            row_norms = np.linalg.norm(embedding, axis=1, keepdims=True)
            embedding = embedding / np.maximum(row_norms, 1e-9)

            model = KMeans(n_clusters=k, n_init=10, random_state=0)
            labels = model.fit_predict(embedding)
            if len(set(labels)) < 2:
                continue
            per_sample = silhouette_samples(embedding, labels)
            mean_silhouette = float(np.mean(per_sample))
            if mean_silhouette > best_silhouette:
                best_silhouette = mean_silhouette
                best_labels = labels
                best_per_sample = per_sample

        if best_silhouette == -2.0:
            return ["A"] * n_segments, [0.5] * n_segments

        cluster_letter: dict[int, str] = {}
        out_labels: list[str] = []
        for cluster_id in best_labels:
            if int(cluster_id) not in cluster_letter:
                cluster_letter[int(cluster_id)] = _letter(len(cluster_letter))
            out_labels.append(cluster_letter[int(cluster_id)])

        confidences = [float(np.clip((value + 1.0) / 2.0, 0.0, 1.0)) for value in best_per_sample]
        return out_labels, confidences

    def _build_sections(
        self,
        features: _Features,
        boundaries: list[float],
        snapped_flags: dict[float, bool | None],
        boundary_confidences: dict[float, float],
        duration: float,
    ) -> list[Section]:
        n_segments = len(boundaries) - 1
        chroma_segment_vectors = np.vstack(
            [
                self._segment_vector(features.chroma_beat, features.frame_times, start, end)
                for start, end in zip(boundaries, boundaries[1:])
            ]
        )
        mfcc_segment_vectors = np.vstack(
            [
                self._segment_vector(features.mfcc_beat, features.frame_times, start, end)
                for start, end in zip(boundaries, boundaries[1:])
            ]
        )
        combined = np.hstack([chroma_segment_vectors, mfcc_segment_vectors])

        labels, group_confidences = self._assign_labels(combined)
        if len(labels) != n_segments:
            labels = (labels * n_segments)[:n_segments]
            group_confidences = (group_confidences * n_segments)[:n_segments]

        beat_tracked = features.beat.use_beat_sync and features.beat.beat_times.size > 0
        sections: list[Section] = []
        for index, (start, end, label, group_confidence) in enumerate(
            zip(boundaries, boundaries[1:], labels, group_confidences), start=1
        ):
            is_last = index == n_segments
            end_seconds = duration if is_last else round(end, 6)
            sections.append(
                Section(
                    index=index,
                    label=label,
                    start_seconds=round(start, 6),
                    end_seconds=round(end_seconds, 6),
                    boundary_confidence=round(boundary_confidences.get(end, 0.6), 4),
                    group_confidence=round(group_confidence, 4),
                    snapped_to_beat=snapped_flags.get(end, None) if beat_tracked else None,
                )
            )
        return sections
```

- [ ] **Step 4: Run analyzer tests**

```powershell
python -m pytest tests/test_hybrid_analyzer.py -q
```

Expected: PASS. The new tests cover: ambiguous (single-tone) audio, ABAB grouping (relaxed assertion: at least the first label is `A` and appears at least twice), `max_sections=1` short-circuit, fixed-hop fallback on short clips, `describe()` shape, config validation, audio input validation, and the bench-fixture regression (boundary F@3s ≥ 0.5).

- [ ] **Step 5: Run the full suite**

```powershell
python -m pytest -q
```

Expected: PASS. Existing pipeline/CLI/API/web/audio tests still work because `analyze_file` still passes only `min_section_seconds` / `max_sections` to `AnalyzerConfig`, which still accepts those kwargs.

- [ ] **Step 6: Commit**

```powershell
git add src/songslice/analyzers/hybrid_local.py tests/test_hybrid_analyzer.py
git commit -m "feat: rewrite hybrid analyzer with SSM novelty and Laplacian-style grouping"
```

---

### Task 9: Bench CLI Command

**Files:**
- Modify: `src/songslice/cli.py`
- Modify: `tests/test_cli.py`

The bench command iterates a manifest, runs the analyzer per track, scores against the loaded reference, prints a table to stdout, and optionally writes a JSON report.

- [ ] **Step 1: Write failing bench CLI tests**

Append to `tests/test_cli.py`:

```python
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

    from typer.testing import CliRunner
    from songslice.cli import app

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

    from typer.testing import CliRunner
    from songslice.cli import app

    result = CliRunner().invoke(app, ["bench", "--manifest", str(manifest)])

    assert result.exit_code == 1
```

- [ ] **Step 2: Run bench CLI tests to verify they fail**

```powershell
python -m pytest tests/test_cli.py -q
```

Expected: bench tests FAIL with `Error: No such command 'bench'.`.

- [ ] **Step 3: Implement the bench command**

Replace the contents of `src/songslice/cli.py` with:

```python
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
```

- [ ] **Step 4: Run CLI tests**

```powershell
python -m pytest tests/test_cli.py -q
```

Expected: PASS.

- [ ] **Step 5: Smoke-test the bench command on the committed fixture**

```powershell
@'
[[tracks]]
id = "synth_aba"
audio = "tests/fixtures/bench/synth_aba.wav"
annotations = "tests/fixtures/bench/synth_aba.lab"
format = "isophonics"
'@ | Out-File -Encoding utf8 tmp-bench.toml
songslice bench --manifest tmp-bench.toml --min-section-seconds 1 --max-sections 8 --report tmp-bench-report.json
Remove-Item tmp-bench.toml, tmp-bench-report.json
```

Expected: prints a `synth_aba` row and a `mean` row, exits 0. The JSON report is written and deleted by the cleanup line.

- [ ] **Step 6: Commit**

```powershell
git add src/songslice/cli.py tests/test_cli.py
git commit -m "feat: add songslice bench CLI command"
```

---

### Task 10: Final Verification And Documentation

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update the README with bench usage**

Append the following section to `README.md` after the existing `## Output` section (before the `## Local Analysis` section if present):

```markdown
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
```

- [ ] **Step 2: Run the full test suite**

```powershell
python -m pytest -q
```

Expected: PASS for all tests, including `tests/test_hybrid_analyzer.py::test_hybrid_analyzer_beats_baseline_on_fixture`.

- [ ] **Step 3: Smoke-test end-to-end with the existing analyze flow**

```powershell
@'
from pathlib import Path
import numpy as np
import soundfile as sf

sr = 22050
section_a = (0.4 * np.sin(2 * np.pi * 220 * np.arange(sr * 2, dtype=np.float32) / sr)).astype(np.float32)
section_b = (0.4 * np.sin(2 * np.pi * 330 * np.arange(sr * 2, dtype=np.float32) / sr)).astype(np.float32)
audio = np.concatenate([section_a, section_b, section_a, section_b])
Path("tmp-smoke").mkdir(exist_ok=True)
sf.write("tmp-smoke/smoke.wav", audio, sr)
'@ | python -
songslice analyze .\tmp-smoke\smoke.wav --out .\tmp-smoke\exports --min-section-seconds 1 --max-sections 8
Get-Content .\tmp-smoke\exports\sections.json
Remove-Item -Recurse .\tmp-smoke
```

Expected: `Detected structure:` line printed; the JSON includes a `structure` field with letters separated by spaces; if beat tracking succeeded on the synthetic audio, the JSON contains an `estimated_tempo_bpm` key.

- [ ] **Step 4: Commit documentation**

```powershell
git add README.md
git commit -m "docs: document songslice bench command"
```

- [ ] **Step 5: Final status check**

```powershell
git status --short
```

Expected: no output.

- [ ] **Step 6: Hand back the worktree branch name**

Report the active branch (so the user knows where to merge from):

```powershell
git rev-parse --abbrev-ref HEAD
```

Expected: prints the worktree branch (the one created in Task 1). Hand this name back to the user.

---

## Spec Coverage Check

- Eval harness (`songslice bench`, mir_eval scoring at ±0.5s and ±3s + pairwise F): Task 5 (scorer), Task 6 (corpus), Task 9 (CLI).
- SALAMI / Isophonics annotation loaders: Task 4.
- HPSS + chroma_cens + MFCC: Task 8 `_extract_features`.
- Beat-synchronous frames with fallback: Task 8 `_track_beats` + `_extract_features`.
- SSM (harmonic + timbral, averaged): Task 8 `_detect_boundaries`.
- Foote checkerboard novelty: Task 8 `_checkerboard_kernel` + `_diagonal_correlation`.
- Beat snapping with `boundary_snap_beats` window: Task 8 `_snap_to_beats` (uses beat period × `boundary_snap_beats` as the time window; the spec mentions downbeat estimation but defines the actual snap rule as beat-level).
- Laplacian-style grouping with silhouette-selected `k`: Task 8 `_assign_labels` builds a segment-level cosine affinity, adds a path-enhancement bonus on adjacent segments, computes the normalized Laplacian, takes the first `k` eigenvectors as the segment embedding, and sweeps `k` ∈ [2, `max_groups`] picking the highest mean silhouette.
- Confidence values (boundary = novelty/max; group = rescaled silhouette; overall = mean): Task 8 `_detect_boundaries`, `_assign_labels`, `analyze`.
- AnalyzerConfig field changes: Task 3.
- Analyzer Protocol additions (`supports_beat_sync`, `describe`): Task 3 + Task 8.
- Data-model additive fields (`snapped_to_beat`, `estimated_tempo_bpm`): Task 2.
- Error handling (beat-track failure, HPSS on silence, n_segments<2, missing audio in bench, malformed manifest): Task 8 `_track_beats`/`_extract_features`/`_assign_labels`, Task 6 `iter_tracks`/`load_manifest`, Task 9.
- Fixture-backed regression test: Task 7 + Task 8.
- Annotation-loader tests, scorer tests, corpus tests: Tasks 4–6.
- README usage docs: Task 10.
- `mir_eval` as dev dep (not runtime): Task 1.
