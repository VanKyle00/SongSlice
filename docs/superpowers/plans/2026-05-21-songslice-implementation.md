# SongSlice Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local automatic audio section slicer that exports A/B/C-labeled audio slices plus JSON/CSV timeline metadata.

**Architecture:** Implement a Python core package first, with analysis, timeline validation, and export logic isolated from delivery surfaces. Add a Typer CLI, then a FastAPI local API, then a static web UI that calls the API.

**Tech Stack:** Python 3.11+, pytest, librosa, numpy, scipy, scikit-learn, soundfile, Typer, FastAPI, Uvicorn, plain HTML/CSS/JavaScript.

---

## File Structure

Create this structure:

```text
C:\Users\Administrator\SongSlice\
  pyproject.toml
  README.md
  .gitignore
  src\
    songslice\
      __init__.py
      models.py
      audio.py
      pipeline.py
      cli.py
      api.py
      analyzers\
        __init__.py
        base.py
        hybrid_local.py
      web\
        index.html
        styles.css
        app.js
  tests\
    conftest.py
    test_import.py
    test_models.py
    test_audio.py
    test_hybrid_analyzer.py
    test_pipeline.py
    test_cli.py
    test_api.py
    test_web_assets.py
```

Responsibilities:

- `models.py`: immutable section and timeline data objects plus validation and serialization.
- `audio.py`: audio loading, filename formatting, and slice export.
- `analyzers/base.py`: analyzer protocol and analyzer configuration.
- `analyzers/hybrid_local.py`: local DSP/feature-based boundary detection and A/B/C grouping.
- `pipeline.py`: orchestration for file input, analysis, export, and metadata writing.
- `cli.py`: developer-facing command line entry point.
- `api.py`: local FastAPI app used by the web UI.
- `web/*`: static browser UI for upload, progress, timeline display, and downloads.
- `tests/*`: focused tests for each boundary and delivery surface.

---

### Task 1: Project Scaffold

**Files:**
- Create: `C:\Users\Administrator\SongSlice\pyproject.toml`
- Create: `C:\Users\Administrator\SongSlice\.gitignore`
- Create: `C:\Users\Administrator\SongSlice\src\songslice\__init__.py`
- Create: `C:\Users\Administrator\SongSlice\src\songslice\analyzers\__init__.py`
- Create: `C:\Users\Administrator\SongSlice\tests\test_import.py`

- [ ] **Step 1: Create packaging config**

Create `pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=69", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "songslice"
version = "0.1.0"
description = "Local automatic audio section slicing with A/B/C structure labels."
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
  "fastapi>=0.111",
  "librosa>=0.10.2",
  "numpy>=1.26",
  "python-multipart>=0.0.9",
  "scikit-learn>=1.4",
  "scipy>=1.12",
  "soundfile>=0.12",
  "typer>=0.12",
  "uvicorn[standard]>=0.30"
]

[project.optional-dependencies]
dev = [
  "httpx>=0.27",
  "pytest>=8.2"
]

[project.scripts]
songslice = "songslice.cli:app"

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
songslice = ["web/*.html", "web/*.css", "web/*.js"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

- [ ] **Step 2: Create ignore rules**

Create `.gitignore`:

```gitignore
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.ruff_cache/
dist/
build/
*.egg-info/
exports/
.superpowers/
```

- [ ] **Step 3: Install dev dependencies**

Run:

```powershell
python -m pip install -e ".[dev]"
```

Expected: exit code `0`.

- [ ] **Step 4: Write the failing import smoke test**

Create `tests/test_import.py`:

```python
import songslice


def test_package_exposes_version():
    assert songslice.__version__ == "0.1.0"
```

- [ ] **Step 5: Run test to verify it fails**

Run:

```powershell
python -m pytest tests/test_import.py -q
```

Expected: FAIL with `ModuleNotFoundError` or `AttributeError` because the package file is not created yet.

- [ ] **Step 6: Create package init files**

Create `src/songslice/__init__.py`:

```python
"""SongSlice: local automatic audio section slicing."""

__version__ = "0.1.0"
```

Create `src/songslice/analyzers/__init__.py`:

```python
"""Analyzer implementations for SongSlice."""
```

- [ ] **Step 7: Run test to verify it passes**

Run:

```powershell
python -m pytest tests/test_import.py -q
```

Expected: PASS.

- [ ] **Step 8: Commit scaffold**

Run:

```powershell
git add pyproject.toml .gitignore src/songslice/__init__.py src/songslice/analyzers/__init__.py tests/test_import.py
git commit -m "chore: scaffold SongSlice package"
```

---

### Task 2: Timeline Models And Validation

**Files:**
- Create: `C:\Users\Administrator\SongSlice\src\songslice\models.py`
- Create: `C:\Users\Administrator\SongSlice\tests\test_models.py`

- [ ] **Step 1: Write failing model tests**

Create `tests/test_models.py`:

```python
import pytest

from songslice.models import Section, SectionTimeline, TimelineValidationError


def test_timeline_serializes_structure_and_section_duration():
    timeline = SectionTimeline(
        source_file="song.wav",
        duration_seconds=8.0,
        overall_confidence=0.75,
        sections=[
            Section(1, "A", 0.0, 2.0, 0.8, 0.7, "01_A_0m00s-0m02s.wav"),
            Section(2, "B", 2.0, 5.0, 0.9, 0.8, "02_B_0m02s-0m05s.wav"),
            Section(3, "A", 5.0, 8.0, 0.85, 0.72, "03_A_0m05s-0m08s.wav"),
        ],
    )

    timeline.validate()

    assert timeline.structure == "A B A"
    assert timeline.sections[1].duration_seconds == 3.0
    assert timeline.to_dict()["sections"][0]["label"] == "A"


def test_timeline_rejects_overlapping_sections():
    timeline = SectionTimeline(
        source_file="song.wav",
        duration_seconds=4.0,
        overall_confidence=0.5,
        sections=[
            Section(1, "A", 0.0, 2.5, 0.5, 0.5),
            Section(2, "B", 2.0, 4.0, 0.5, 0.5),
        ],
    )

    with pytest.raises(TimelineValidationError, match="overlap"):
        timeline.validate()


def test_timeline_rejects_gaps_larger_than_tolerance():
    timeline = SectionTimeline(
        source_file="song.wav",
        duration_seconds=4.0,
        overall_confidence=0.5,
        sections=[
            Section(1, "A", 0.0, 1.0, 0.5, 0.5),
            Section(2, "B", 2.0, 4.0, 0.5, 0.5),
        ],
    )

    with pytest.raises(TimelineValidationError, match="gap"):
        timeline.validate()
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
python -m pytest tests/test_models.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'songslice.models'`.

- [ ] **Step 3: Implement models**

Create `src/songslice/models.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any


class TimelineValidationError(ValueError):
    """Raised when a section timeline is internally inconsistent."""


def _require_confidence(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise TimelineValidationError(f"{name} must be between 0.0 and 1.0")


@dataclass(frozen=True)
class Section:
    index: int
    label: str
    start_seconds: float
    end_seconds: float
    boundary_confidence: float
    group_confidence: float
    slice_file: str | None = None

    @property
    def duration_seconds(self) -> float:
        return round(self.end_seconds - self.start_seconds, 6)

    def with_slice_file(self, slice_file: str) -> "Section":
        return replace(self, slice_file=slice_file)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "label": self.label,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "duration_seconds": self.duration_seconds,
            "boundary_confidence": self.boundary_confidence,
            "group_confidence": self.group_confidence,
            "slice_file": self.slice_file,
        }


@dataclass(frozen=True)
class SectionTimeline:
    source_file: str
    duration_seconds: float
    overall_confidence: float
    sections: list[Section] = field(default_factory=list)

    @property
    def structure(self) -> str:
        return " ".join(section.label for section in self.sections)

    def validate(self, tolerance_seconds: float = 0.05) -> None:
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
            if section.start_seconds < -tolerance_seconds:
                raise TimelineValidationError("section starts before track start")
            if section.end_seconds > self.duration_seconds + tolerance_seconds:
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

    def with_sections(self, sections: list[Section]) -> "SectionTimeline":
        return replace(self, sections=sections)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "duration_seconds": self.duration_seconds,
            "overall_confidence": self.overall_confidence,
            "structure": self.structure,
            "sections": [section.to_dict() for section in self.sections],
        }
```

- [ ] **Step 4: Run model tests**

Run:

```powershell
python -m pytest tests/test_models.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit models**

Run:

```powershell
git add src/songslice/models.py tests/test_models.py
git commit -m "feat: add section timeline models"
```

---

### Task 3: Audio Loading And Slice Export

**Files:**
- Create: `C:\Users\Administrator\SongSlice\src\songslice\audio.py`
- Create: `C:\Users\Administrator\SongSlice\tests\conftest.py`
- Create: `C:\Users\Administrator\SongSlice\tests\test_audio.py`

- [ ] **Step 1: Add shared synthetic audio helpers**

Create `tests/conftest.py`:

```python
from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def sine_wave():
    def _sine_wave(frequency: float, seconds: float, sr: int = 22050) -> np.ndarray:
        samples = int(seconds * sr)
        t = np.arange(samples, dtype=np.float32) / sr
        return (0.4 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)

    return _sine_wave


@pytest.fixture
def write_wav():
    def _write_wav(path, audio: np.ndarray, sr: int = 22050) -> None:
        sf.write(path, audio, sr)

    return _write_wav
```

- [ ] **Step 2: Write failing audio tests**

Create `tests/test_audio.py`:

```python
from pathlib import Path

import numpy as np
import soundfile as sf

from songslice.audio import build_slice_filename, export_slices, load_audio
from songslice.models import Section, SectionTimeline


def test_load_audio_returns_mono_float_audio(tmp_path, sine_wave, write_wav):
    input_path = tmp_path / "tone.wav"
    write_wav(input_path, sine_wave(220, 1.0), 22050)

    audio, sr = load_audio(input_path, target_sr=16000)

    assert sr == 16000
    assert audio.ndim == 1
    assert audio.dtype == np.float32
    assert 15000 <= len(audio) <= 17000


def test_build_slice_filename_uses_order_label_and_times():
    assert build_slice_filename(2, "B", 18.2, 52.7) == "02_B_0m18s-0m53s.wav"


def test_export_slices_writes_files_and_updates_timeline(tmp_path, sine_wave):
    audio = sine_wave(220, 1.0)
    timeline = SectionTimeline(
        source_file="song.wav",
        duration_seconds=1.0,
        overall_confidence=0.8,
        sections=[
            Section(1, "A", 0.0, 0.4, 0.8, 0.8),
            Section(2, "B", 0.4, 1.0, 0.8, 0.8),
        ],
    )

    updated = export_slices(audio, 22050, timeline, tmp_path)

    assert [section.slice_file for section in updated.sections] == [
        "01_A_0m00s-0m00s.wav",
        "02_B_0m00s-0m01s.wav",
    ]
    for section in updated.sections:
        path = tmp_path / section.slice_file
        assert path.exists()
        data, sr = sf.read(path)
        assert sr == 22050
        assert len(data) > 0
```

- [ ] **Step 3: Run audio tests to verify they fail**

Run:

```powershell
python -m pytest tests/test_audio.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'songslice.audio'`.

- [ ] **Step 4: Implement audio helpers**

Create `src/songslice/audio.py`:

```python
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from songslice.models import Section, SectionTimeline


def load_audio(path: str | Path, target_sr: int = 22050) -> tuple[np.ndarray, int]:
    audio, sr = librosa.load(Path(path), sr=target_sr, mono=True)
    return audio.astype(np.float32), int(sr)


def _format_seconds(seconds: float) -> str:
    rounded = int(round(seconds))
    minutes, remaining_seconds = divmod(rounded, 60)
    return f"{minutes}m{remaining_seconds:02d}s"


def build_slice_filename(index: int, label: str, start_seconds: float, end_seconds: float) -> str:
    safe_label = "".join(char for char in label if char.isalnum()) or "X"
    return (
        f"{index:02d}_{safe_label}_"
        f"{_format_seconds(start_seconds)}-{_format_seconds(end_seconds)}.wav"
    )


def export_slices(
    audio: np.ndarray,
    sr: int,
    timeline: SectionTimeline,
    output_dir: str | Path,
) -> SectionTimeline:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    exported_sections: list[Section] = []
    for section in timeline.sections:
        start_sample = max(0, int(round(section.start_seconds * sr)))
        end_sample = min(len(audio), int(round(section.end_seconds * sr)))
        slice_audio = audio[start_sample:end_sample]
        filename = build_slice_filename(
            section.index,
            section.label,
            section.start_seconds,
            section.end_seconds,
        )
        sf.write(output_path / filename, slice_audio, sr)
        exported_sections.append(replace(section, slice_file=filename))

    updated = timeline.with_sections(exported_sections)
    updated.validate()
    return updated
```

- [ ] **Step 5: Run audio tests**

Run:

```powershell
python -m pytest tests/test_audio.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit audio helpers**

Run:

```powershell
git add src/songslice/audio.py tests/conftest.py tests/test_audio.py
git commit -m "feat: add audio loading and slicing"
```

---

### Task 4: Hybrid Local Analyzer

**Files:**
- Create: `C:\Users\Administrator\SongSlice\src\songslice\analyzers\base.py`
- Create: `C:\Users\Administrator\SongSlice\src\songslice\analyzers\hybrid_local.py`
- Create: `C:\Users\Administrator\SongSlice\tests\test_hybrid_analyzer.py`

- [ ] **Step 1: Write failing analyzer tests**

Create `tests/test_hybrid_analyzer.py`:

```python
import numpy as np

from songslice.analyzers.base import AnalyzerConfig
from songslice.analyzers.hybrid_local import HybridLocalAnalyzer


def test_hybrid_analyzer_returns_valid_timeline_for_ambiguous_audio(sine_wave):
    audio = sine_wave(220, 3.0)
    analyzer = HybridLocalAnalyzer(AnalyzerConfig(min_section_seconds=1.0, max_sections=6))

    timeline = analyzer.analyze(audio, 22050, "tone.wav")

    timeline.validate()
    assert timeline.source_file == "tone.wav"
    assert timeline.sections[0].label == "A"
    assert timeline.overall_confidence >= 0.0


def test_hybrid_analyzer_groups_repeated_synthetic_sections(sine_wave):
    section_a = sine_wave(220, 1.5)
    section_b = sine_wave(440, 1.5)
    audio = np.concatenate([section_a, section_b, section_a, section_b])
    analyzer = HybridLocalAnalyzer(
        AnalyzerConfig(
            min_section_seconds=1.0,
            max_sections=8,
            novelty_percentile=55.0,
            similarity_threshold=0.84,
        )
    )

    timeline = analyzer.analyze(audio, 22050, "abab.wav")

    timeline.validate(tolerance_seconds=0.15)
    assert len(timeline.sections) >= 3
    assert timeline.structure.count("A") >= 2
```

- [ ] **Step 2: Run analyzer tests to verify they fail**

Run:

```powershell
python -m pytest tests/test_hybrid_analyzer.py -q
```

Expected: FAIL with `ModuleNotFoundError` for analyzer modules.

- [ ] **Step 3: Implement analyzer interface**

Create `src/songslice/analyzers/base.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from songslice.models import SectionTimeline


@dataclass(frozen=True)
class AnalyzerConfig:
    min_section_seconds: float = 8.0
    max_sections: int = 16
    hop_length: int = 512
    novelty_percentile: float = 75.0
    similarity_threshold: float = 0.9


class Analyzer(Protocol):
    name: str

    def analyze(self, audio: np.ndarray, sr: int, source_file: str) -> SectionTimeline:
        ...
```

- [ ] **Step 4: Implement hybrid analyzer**

Create `src/songslice/analyzers/hybrid_local.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from songslice.analyzers.base import AnalyzerConfig
from songslice.models import Section, SectionTimeline


def _letter(index: int) -> str:
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if index < len(alphabet):
        return alphabet[index]
    return f"Z{index - len(alphabet) + 1}"


def _zscore(features: np.ndarray) -> np.ndarray:
    mean = features.mean(axis=1, keepdims=True)
    std = features.std(axis=1, keepdims=True)
    return (features - mean) / np.maximum(std, 1e-6)


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator <= 1e-9:
        return 0.0
    return float(np.dot(left, right) / denominator)


@dataclass
class _Group:
    label: str
    vectors: list[np.ndarray]

    @property
    def centroid(self) -> np.ndarray:
        return np.mean(np.vstack(self.vectors), axis=0)


class HybridLocalAnalyzer:
    name = "hybrid_local"

    def __init__(self, config: AnalyzerConfig | None = None) -> None:
        self.config = config or AnalyzerConfig()

    def analyze(self, audio: np.ndarray, sr: int, source_file: str) -> SectionTimeline:
        duration = len(audio) / sr
        if duration <= 0:
            raise ValueError("audio duration must be positive")

        features = self._extract_features(audio, sr)
        boundaries, boundary_confidences = self._detect_boundaries(features, duration, sr)
        sections = self._build_sections(features, boundaries, boundary_confidences, duration, sr)
        confidence_values = [
            (section.boundary_confidence + section.group_confidence) / 2 for section in sections
        ]
        overall_confidence = float(np.clip(np.mean(confidence_values), 0.0, 1.0))
        timeline = SectionTimeline(
            source_file=source_file,
            duration_seconds=round(duration, 6),
            overall_confidence=round(overall_confidence, 4),
            sections=sections,
        )
        timeline.validate(tolerance_seconds=0.15)
        return timeline

    def _extract_features(self, audio: np.ndarray, sr: int) -> np.ndarray:
        hop = self.config.hop_length
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13, hop_length=hop)[1:]
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr, hop_length=hop)
        rms = librosa.feature.rms(y=audio, hop_length=hop)
        features = np.vstack([mfcc, chroma, rms])
        return _zscore(features)

    def _detect_boundaries(
        self,
        features: np.ndarray,
        duration: float,
        sr: int,
    ) -> tuple[list[float], dict[float, float]]:
        min_gap = self.config.min_section_seconds
        if duration <= min_gap * 1.5 or features.shape[1] < 4:
            return [0.0, duration], {0.0: 0.6, duration: 0.6}

        novelty = np.linalg.norm(np.diff(features, axis=1), axis=0)
        if novelty.size >= 7:
            kernel = np.ones(7) / 7
            novelty = np.convolve(novelty, kernel, mode="same")

        times = librosa.frames_to_time(
            np.arange(1, features.shape[1]),
            sr=sr,
            hop_length=self.config.hop_length,
        )
        threshold = float(np.percentile(novelty, self.config.novelty_percentile))
        peak_indexes = [
            index
            for index in range(1, len(novelty) - 1)
            if novelty[index] >= threshold
            and novelty[index] >= novelty[index - 1]
            and novelty[index] >= novelty[index + 1]
        ]
        ranked = sorted(peak_indexes, key=lambda index: novelty[index], reverse=True)
        selected: list[float] = []
        for index in ranked:
            time = float(times[index])
            if time < min_gap or duration - time < min_gap:
                continue
            if all(abs(time - existing) >= min_gap for existing in selected):
                selected.append(time)
            if len(selected) >= self.config.max_sections - 1:
                break

        if not selected and duration >= min_gap * 2:
            selected = [duration / 2]

        max_novelty = float(np.max(novelty)) if novelty.size else 1.0
        confidences = {0.0: 0.7, duration: 0.7}
        for time in selected:
            nearest_index = int(np.argmin(np.abs(times - time)))
            confidences[time] = float(np.clip(novelty[nearest_index] / max(max_novelty, 1e-6), 0.1, 1.0))

        return [0.0, *sorted(selected), duration], confidences

    def _build_sections(
        self,
        features: np.ndarray,
        boundaries: list[float],
        boundary_confidences: dict[float, float],
        duration: float,
        sr: int,
    ) -> list[Section]:
        frame_times = librosa.frames_to_time(
            np.arange(features.shape[1]),
            sr=sr,
            hop_length=self.config.hop_length,
        )
        vectors = [
            self._segment_vector(features, frame_times, start, end)
            for start, end in zip(boundaries, boundaries[1:])
        ]
        labels, group_confidences = self._assign_labels(vectors)

        sections: list[Section] = []
        for index, (start, end, label, group_confidence) in enumerate(
            zip(boundaries, boundaries[1:], labels, group_confidences),
            start=1,
        ):
            is_last = index == len(boundaries) - 1
            end_seconds = duration if is_last else round(end, 6)
            sections.append(
                Section(
                    index=index,
                    label=label,
                    start_seconds=round(start, 6),
                    end_seconds=round(end_seconds, 6),
                    boundary_confidence=round(boundary_confidences.get(end, 0.6), 4),
                    group_confidence=round(group_confidence, 4),
                )
            )
        return sections

    def _segment_vector(
        self,
        features: np.ndarray,
        frame_times: np.ndarray,
        start: float,
        end: float,
    ) -> np.ndarray:
        mask = (frame_times >= start) & (frame_times < end)
        if not np.any(mask):
            nearest = int(np.argmin(np.abs(frame_times - start)))
            return features[:, nearest]
        return features[:, mask].mean(axis=1)

    def _assign_labels(self, vectors: list[np.ndarray]) -> tuple[list[str], list[float]]:
        groups: list[_Group] = []
        labels: list[str] = []
        confidences: list[float] = []

        for vector in vectors:
            best_index = -1
            best_similarity = -1.0
            for index, group in enumerate(groups):
                similarity = _cosine_similarity(vector, group.centroid)
                if similarity > best_similarity:
                    best_index = index
                    best_similarity = similarity

            if best_index >= 0 and best_similarity >= self.config.similarity_threshold:
                group = groups[best_index]
                group.vectors.append(vector)
                labels.append(group.label)
                confidences.append(float(np.clip(best_similarity, 0.0, 1.0)))
            else:
                label = _letter(len(groups))
                groups.append(_Group(label, [vector]))
                labels.append(label)
                confidences.append(0.6)

        return labels, confidences
```

- [ ] **Step 5: Run analyzer tests**

Run:

```powershell
python -m pytest tests/test_hybrid_analyzer.py -q
```

Expected: PASS.

- [ ] **Step 6: Run model, audio, and analyzer tests together**

Run:

```powershell
python -m pytest tests/test_models.py tests/test_audio.py tests/test_hybrid_analyzer.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit analyzer**

Run:

```powershell
git add src/songslice/analyzers/base.py src/songslice/analyzers/hybrid_local.py tests/test_hybrid_analyzer.py
git commit -m "feat: add hybrid local analyzer"
```

---

### Task 5: Core Pipeline And Metadata Export

**Files:**
- Create: `C:\Users\Administrator\SongSlice\src\songslice\pipeline.py`
- Create: `C:\Users\Administrator\SongSlice\tests\test_pipeline.py`

- [ ] **Step 1: Write failing pipeline tests**

Create `tests/test_pipeline.py`:

```python
import csv
import json

from songslice.pipeline import analyze_file


def test_analyze_file_exports_slices_and_metadata(tmp_path, sine_wave, write_wav):
    input_path = tmp_path / "song.wav"
    write_wav(input_path, sine_wave(220, 2.5), 22050)
    output_dir = tmp_path / "exports"

    result = analyze_file(
        input_path,
        output_dir,
        min_section_seconds=1.0,
        max_sections=4,
    )

    assert result.timeline_path == output_dir / "sections.json"
    assert result.csv_path == output_dir / "sections.csv"
    assert result.timeline_path.exists()
    assert result.csv_path.exists()
    assert result.timeline.sections
    assert all((output_dir / section.slice_file).exists() for section in result.timeline.sections)

    payload = json.loads(result.timeline_path.read_text(encoding="utf-8"))
    assert payload["structure"] == result.timeline.structure

    rows = list(csv.DictReader(result.csv_path.open(encoding="utf-8")))
    assert rows[0]["label"] == result.timeline.sections[0].label
```

- [ ] **Step 2: Run pipeline test to verify it fails**

Run:

```powershell
python -m pytest tests/test_pipeline.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'songslice.pipeline'`.

- [ ] **Step 3: Implement pipeline**

Create `src/songslice/pipeline.py`:

```python
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from songslice.analyzers.base import AnalyzerConfig
from songslice.analyzers.hybrid_local import HybridLocalAnalyzer
from songslice.audio import export_slices, load_audio
from songslice.models import SectionTimeline


@dataclass(frozen=True)
class AnalysisResult:
    timeline: SectionTimeline
    output_dir: Path
    timeline_path: Path
    csv_path: Path


def write_metadata(timeline: SectionTimeline, output_dir: str | Path) -> tuple[Path, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    timeline_path = output_path / "sections.json"
    csv_path = output_path / "sections.csv"

    timeline_path.write_text(
        json.dumps(timeline.to_dict(), indent=2),
        encoding="utf-8",
    )

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "index",
                "label",
                "start_seconds",
                "end_seconds",
                "duration_seconds",
                "boundary_confidence",
                "group_confidence",
                "slice_file",
            ],
        )
        writer.writeheader()
        for section in timeline.sections:
            writer.writerow(section.to_dict())

    return timeline_path, csv_path


def analyze_file(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    target_sr: int = 22050,
    min_section_seconds: float = 8.0,
    max_sections: int = 16,
) -> AnalysisResult:
    source_path = Path(input_path)
    output_path = Path(output_dir)
    audio, sr = load_audio(source_path, target_sr=target_sr)
    analyzer = HybridLocalAnalyzer(
        AnalyzerConfig(
            min_section_seconds=min_section_seconds,
            max_sections=max_sections,
        )
    )
    timeline = analyzer.analyze(audio, sr, source_path.name)
    timeline = export_slices(audio, sr, timeline, output_path)
    timeline_path, csv_path = write_metadata(timeline, output_path)
    return AnalysisResult(timeline, output_path, timeline_path, csv_path)
```

- [ ] **Step 4: Run pipeline test**

Run:

```powershell
python -m pytest tests/test_pipeline.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit pipeline**

Run:

```powershell
git add src/songslice/pipeline.py tests/test_pipeline.py
git commit -m "feat: add analysis pipeline"
```

---

### Task 6: CLI

**Files:**
- Create: `C:\Users\Administrator\SongSlice\src\songslice\cli.py`
- Create: `C:\Users\Administrator\SongSlice\tests\test_cli.py`

- [ ] **Step 1: Write failing CLI tests**

Create `tests/test_cli.py`:

```python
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
```

- [ ] **Step 2: Run CLI test to verify it fails**

Run:

```powershell
python -m pytest tests/test_cli.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'songslice.cli'`.

- [ ] **Step 3: Implement CLI**

Create `src/songslice/cli.py`:

```python
from __future__ import annotations

from pathlib import Path

import typer

from songslice.pipeline import analyze_file


app = typer.Typer(help="Local automatic audio section slicing.")


@app.command()
def analyze(
    input_file: Path = typer.Argument(..., exists=True, readable=True, help="Audio file to analyze."),
    out: Path = typer.Option(Path("exports"), "--out", "-o", help="Output directory."),
    min_section_seconds: float = typer.Option(8.0, help="Minimum section duration."),
    max_sections: int = typer.Option(16, help="Maximum number of sections."),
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
```

- [ ] **Step 4: Run CLI test**

Run:

```powershell
python -m pytest tests/test_cli.py -q
```

Expected: PASS.

- [ ] **Step 5: Verify installed command**

Run:

```powershell
songslice --help
```

Expected: output includes `Local automatic audio section slicing`.

- [ ] **Step 6: Commit CLI**

Run:

```powershell
git add src/songslice/cli.py tests/test_cli.py
git commit -m "feat: add SongSlice CLI"
```

---

### Task 7: Local API

**Files:**
- Create: `C:\Users\Administrator\SongSlice\src\songslice\api.py`
- Create: `C:\Users\Administrator\SongSlice\tests\test_api.py`

- [ ] **Step 1: Write failing API tests**

Create `tests/test_api.py`:

```python
from fastapi.testclient import TestClient

from songslice.api import create_app


def test_api_creates_job_and_returns_timeline(tmp_path, sine_wave, write_wav):
    input_path = tmp_path / "song.wav"
    write_wav(input_path, sine_wave(220, 2.5), 22050)
    client = TestClient(create_app(work_dir=tmp_path / "work"))

    with input_path.open("rb") as handle:
        response = client.post(
            "/api/jobs",
            files={"file": ("song.wav", handle, "audio/wav")},
            data={"min_section_seconds": "1.0", "max_sections": "4"},
        )

    assert response.status_code == 200
    job = response.json()
    assert job["status"] == "complete"
    assert job["timeline"]["sections"]
    assert "sections.json" in job["files"]


def test_api_downloads_exported_file(tmp_path, sine_wave, write_wav):
    input_path = tmp_path / "song.wav"
    write_wav(input_path, sine_wave(220, 2.5), 22050)
    client = TestClient(create_app(work_dir=tmp_path / "work"))

    with input_path.open("rb") as handle:
        job = client.post(
            "/api/jobs",
            files={"file": ("song.wav", handle, "audio/wav")},
            data={"min_section_seconds": "1.0", "max_sections": "4"},
        ).json()

    filename = job["files"][0]
    response = client.get(f"/api/jobs/{job['id']}/files/{filename}")

    assert response.status_code == 200
    assert response.content
```

- [ ] **Step 2: Run API tests to verify they fail**

Run:

```powershell
python -m pytest tests/test_api.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'songslice.api'`.

- [ ] **Step 3: Implement local API**

Create `src/songslice/api.py`:

```python
from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from songslice.pipeline import AnalysisResult, analyze_file


def _package_web_dir() -> Path:
    return Path(__file__).parent / "web"


def _job_payload(job_id: str, status: str, result: AnalysisResult | None, error: str | None) -> dict[str, Any]:
    files: list[str] = []
    timeline: dict[str, Any] | None = None
    if result is not None:
        files = sorted(path.name for path in result.output_dir.iterdir() if path.is_file())
        timeline = result.timeline.to_dict()
    return {
        "id": job_id,
        "status": status,
        "progress": 1.0 if status == "complete" else 0.0,
        "timeline": timeline,
        "files": files,
        "error": error,
    }


def create_app(work_dir: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="SongSlice")
    base_dir = Path(work_dir) if work_dir is not None else Path.cwd() / ".songslice"
    uploads_dir = base_dir / "uploads"
    exports_dir = base_dir / "exports"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    exports_dir.mkdir(parents=True, exist_ok=True)

    jobs: dict[str, dict[str, Any]] = {}

    @app.post("/api/jobs")
    async def create_job(
        file: UploadFile = File(...),
        min_section_seconds: float = Form(8.0),
        max_sections: int = Form(16),
    ) -> dict[str, Any]:
        job_id = uuid.uuid4().hex
        job_upload_dir = uploads_dir / job_id
        job_output_dir = exports_dir / job_id
        job_upload_dir.mkdir(parents=True, exist_ok=True)
        job_output_dir.mkdir(parents=True, exist_ok=True)
        input_path = job_upload_dir / file.filename

        with input_path.open("wb") as handle:
            shutil.copyfileobj(file.file, handle)

        jobs[job_id] = {"status": "running", "result": None, "error": None, "output_dir": job_output_dir}
        try:
            result = analyze_file(
                input_path,
                job_output_dir,
                min_section_seconds=min_section_seconds,
                max_sections=max_sections,
            )
            jobs[job_id].update({"status": "complete", "result": result})
        except Exception as exc:
            jobs[job_id].update({"status": "error", "error": str(exc)})

        return _job_payload(job_id, jobs[job_id]["status"], jobs[job_id]["result"], jobs[job_id]["error"])

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return _job_payload(job_id, job["status"], job["result"], job["error"])

    @app.get("/api/jobs/{job_id}/files/{filename}")
    def get_job_file(job_id: str, filename: str) -> FileResponse:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        output_dir = Path(job["output_dir"])
        file_path = output_dir / filename
        if not file_path.exists() or not file_path.is_file():
            raise HTTPException(status_code=404, detail="file not found")
        return FileResponse(file_path, filename=filename)

    web_dir = _package_web_dir()
    if web_dir.exists():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")

    return app


app = create_app()
```

- [ ] **Step 4: Run API tests**

Run:

```powershell
python -m pytest tests/test_api.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit API**

Run:

```powershell
git add src/songslice/api.py tests/test_api.py
git commit -m "feat: add local analysis API"
```

---

### Task 8: Web UI

**Files:**
- Create: `C:\Users\Administrator\SongSlice\src\songslice\web\index.html`
- Create: `C:\Users\Administrator\SongSlice\src\songslice\web\styles.css`
- Create: `C:\Users\Administrator\SongSlice\src\songslice\web\app.js`
- Create: `C:\Users\Administrator\SongSlice\tests\test_web_assets.py`
- Modify: `C:\Users\Administrator\SongSlice\src\songslice\cli.py`

- [ ] **Step 1: Write failing web asset tests**

Create `tests/test_web_assets.py`:

```python
from fastapi.testclient import TestClient

from songslice.api import create_app


def test_web_homepage_served(tmp_path):
    client = TestClient(create_app(work_dir=tmp_path / "work"))

    response = client.get("/")

    assert response.status_code == 200
    assert "SongSlice" in response.text
    assert 'id="upload-form"' in response.text
```

- [ ] **Step 2: Run web test to verify it fails**

Run:

```powershell
python -m pytest tests/test_web_assets.py -q
```

Expected: FAIL because `src/songslice/web/index.html` does not exist.

- [ ] **Step 3: Create homepage**

Create `src/songslice/web/index.html`:

```html
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>SongSlice</title>
    <link rel="stylesheet" href="/styles.css">
  </head>
  <body>
    <main class="app-shell">
      <section class="panel upload-panel">
        <div>
          <h1>SongSlice</h1>
          <p class="subtitle">Local automatic A/B/C section slicing for audio files.</p>
        </div>
        <form id="upload-form">
          <label class="file-picker">
            <span>Choose audio file</span>
            <input id="audio-file" type="file" accept="audio/*" required>
          </label>
          <div class="settings">
            <label>
              <span>Min section seconds</span>
              <input id="min-section-seconds" type="number" value="8" min="1" step="0.5">
            </label>
            <label>
              <span>Max sections</span>
              <input id="max-sections" type="number" value="16" min="1" max="40">
            </label>
          </div>
          <button id="analyze-button" type="submit">Analyze</button>
        </form>
      </section>

      <section class="panel result-panel">
        <div class="status-row">
          <h2>Result</h2>
          <span id="status">Waiting for audio</span>
        </div>
        <div id="summary" class="summary"></div>
        <ol id="timeline" class="timeline"></ol>
        <div id="downloads" class="downloads"></div>
      </section>
    </main>
    <script src="/app.js"></script>
  </body>
</html>
```

- [ ] **Step 4: Create styles**

Create `src/songslice/web/styles.css`:

```css
:root {
  color-scheme: light;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: #f4f1ea;
  color: #202124;
}

* {
  box-sizing: border-box;
}

body {
  margin: 0;
}

.app-shell {
  min-height: 100vh;
  display: grid;
  grid-template-columns: minmax(280px, 380px) minmax(0, 1fr);
  gap: 24px;
  padding: 24px;
}

.panel {
  background: #ffffff;
  border: 1px solid #d9d5cc;
  border-radius: 8px;
  padding: 20px;
}

h1,
h2 {
  margin: 0;
}

.subtitle {
  margin: 8px 0 0;
  color: #5f6368;
}

form,
.settings,
.downloads {
  display: grid;
  gap: 14px;
}

.file-picker {
  display: grid;
  gap: 8px;
  margin-top: 24px;
}

label span {
  display: block;
  margin-bottom: 6px;
  font-size: 0.9rem;
  color: #3c4043;
}

input,
button {
  width: 100%;
  min-height: 42px;
  border-radius: 6px;
  border: 1px solid #c9c3b8;
  padding: 8px 10px;
  font: inherit;
}

button {
  border-color: #1f6feb;
  background: #1f6feb;
  color: #ffffff;
  cursor: pointer;
}

button:disabled {
  cursor: wait;
  opacity: 0.65;
}

.status-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
}

#status {
  color: #5f6368;
}

.summary {
  margin: 18px 0;
  font-weight: 600;
}

.timeline {
  list-style: none;
  padding: 0;
  margin: 0;
  display: grid;
  gap: 10px;
}

.timeline li {
  display: grid;
  grid-template-columns: 48px minmax(120px, 1fr) minmax(90px, auto);
  gap: 12px;
  align-items: center;
  padding: 12px;
  border: 1px solid #e1ded7;
  border-radius: 6px;
}

.badge {
  display: inline-grid;
  place-items: center;
  width: 36px;
  height: 36px;
  border-radius: 999px;
  background: #0f766e;
  color: #ffffff;
  font-weight: 700;
}

.downloads {
  margin-top: 20px;
}

.downloads a {
  color: #1f6feb;
  text-decoration: none;
}

@media (max-width: 760px) {
  .app-shell {
    grid-template-columns: 1fr;
    padding: 14px;
  }
}
```

- [ ] **Step 5: Create browser behavior**

Create `src/songslice/web/app.js`:

```javascript
const form = document.querySelector("#upload-form");
const fileInput = document.querySelector("#audio-file");
const minSectionInput = document.querySelector("#min-section-seconds");
const maxSectionsInput = document.querySelector("#max-sections");
const button = document.querySelector("#analyze-button");
const statusEl = document.querySelector("#status");
const summaryEl = document.querySelector("#summary");
const timelineEl = document.querySelector("#timeline");
const downloadsEl = document.querySelector("#downloads");

function formatSeconds(seconds) {
  const rounded = Math.round(seconds);
  const minutes = Math.floor(rounded / 60);
  const rest = String(rounded % 60).padStart(2, "0");
  return `${minutes}m${rest}s`;
}

function renderJob(job) {
  if (job.status === "error") {
    statusEl.textContent = "Analysis failed";
    summaryEl.textContent = job.error || "The audio file could not be analyzed.";
    timelineEl.innerHTML = "";
    downloadsEl.innerHTML = "";
    return;
  }

  const timeline = job.timeline;
  statusEl.textContent = "Complete";
  summaryEl.textContent = `Structure: ${timeline.structure} · Confidence: ${timeline.overall_confidence.toFixed(2)}`;
  timelineEl.innerHTML = "";
  timeline.sections.forEach((section) => {
    const item = document.createElement("li");
    item.innerHTML = `
      <span class="badge">${section.label}</span>
      <span>${formatSeconds(section.start_seconds)} to ${formatSeconds(section.end_seconds)}</span>
      <span>${Math.round(section.group_confidence * 100)}%</span>
    `;
    timelineEl.appendChild(item);
  });

  downloadsEl.innerHTML = "";
  job.files.forEach((filename) => {
    const link = document.createElement("a");
    link.href = `/api/jobs/${job.id}/files/${encodeURIComponent(filename)}`;
    link.textContent = filename;
    downloadsEl.appendChild(link);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) {
    return;
  }

  const data = new FormData();
  data.append("file", file);
  data.append("min_section_seconds", minSectionInput.value);
  data.append("max_sections", maxSectionsInput.value);

  button.disabled = true;
  statusEl.textContent = "Analyzing";
  summaryEl.textContent = "";
  timelineEl.innerHTML = "";
  downloadsEl.innerHTML = "";

  try {
    const response = await fetch("/api/jobs", { method: "POST", body: data });
    const job = await response.json();
    renderJob(job);
  } catch (error) {
    statusEl.textContent = "Analysis failed";
    summaryEl.textContent = error instanceof Error ? error.message : "Network error";
  } finally {
    button.disabled = false;
  }
});
```

- [ ] **Step 6: Add CLI command to serve web app**

Modify `src/songslice/cli.py` to include `serve`:

```python
from __future__ import annotations

from pathlib import Path

import typer
import uvicorn

from songslice.pipeline import analyze_file


app = typer.Typer(help="Local automatic audio section slicing.")


@app.command()
def analyze(
    input_file: Path = typer.Argument(..., exists=True, readable=True, help="Audio file to analyze."),
    out: Path = typer.Option(Path("exports"), "--out", "-o", help="Output directory."),
    min_section_seconds: float = typer.Option(8.0, help="Minimum section duration."),
    max_sections: int = typer.Option(16, help="Maximum number of sections."),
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
```

- [ ] **Step 7: Run web tests**

Run:

```powershell
python -m pytest tests/test_web_assets.py tests/test_cli.py -q
```

Expected: PASS.

- [ ] **Step 8: Commit web UI**

Run:

```powershell
git add src/songslice/web/index.html src/songslice/web/styles.css src/songslice/web/app.js src/songslice/cli.py tests/test_web_assets.py
git commit -m "feat: add local web interface"
```

---

### Task 9: Documentation And Full Verification

**Files:**
- Create: `C:\Users\Administrator\SongSlice\README.md`

- [ ] **Step 1: Create README**

Create `README.md`:

```markdown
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
```

- [ ] **Step 2: Run the full test suite**

Run:

```powershell
python -m pytest -q
```

Expected: PASS.

- [ ] **Step 3: Run CLI smoke analysis**

Run:

```powershell
@'
from pathlib import Path
import numpy as np
import soundfile as sf

sr = 22050
t = np.arange(sr * 4, dtype=np.float32) / sr
audio = 0.4 * np.sin(2 * np.pi * 220 * t)
Path("tmp-smoke").mkdir(exist_ok=True)
sf.write("tmp-smoke/smoke.wav", audio, sr)
'@ | python -
songslice analyze .\tmp-smoke\smoke.wav --out .\tmp-smoke\exports --min-section-seconds 1 --max-sections 4
```

Expected: output includes `Detected structure:` and `tmp-smoke\exports\sections.json` exists.

- [ ] **Step 4: Start web server for manual check**

Run:

```powershell
songslice serve --port 8000
```

Expected: server starts and prints `Serving SongSlice at http://127.0.0.1:8000`.

- [ ] **Step 5: Browser check**

Open:

```text
http://127.0.0.1:8000
```

Expected:

- The page shows the SongSlice upload form.
- Uploading `tmp-smoke\smoke.wav` completes analysis.
- The page shows a structure summary, timeline rows, and download links.

- [ ] **Step 6: Stop server**

Press `Ctrl+C` in the server terminal.

Expected: server exits cleanly.

- [ ] **Step 7: Commit documentation**

Run:

```powershell
git add README.md
git commit -m "docs: add SongSlice usage guide"
```

- [ ] **Step 8: Final status check**

Run:

```powershell
git status --short
```

Expected: no output.
