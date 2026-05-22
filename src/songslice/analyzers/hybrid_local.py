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
        self._validate_inputs(audio, sr)
        duration = len(audio) / sr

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

    def _validate_inputs(self, audio: np.ndarray, sr: int) -> None:
        if not sr > 0:
            raise ValueError("sample rate must be positive")
        if audio.ndim != 1:
            raise ValueError("audio must be a 1-dimensional array")
        if len(audio) == 0:
            raise ValueError("audio must contain at least one sample")
        if not np.all(np.isfinite(audio)):
            raise ValueError("audio samples must be finite")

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
        if self.config.max_sections == 1:
            return [0.0, duration], {0.0: 0.7, duration: 0.7}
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
            confidences[time] = float(
                np.clip(novelty[nearest_index] / max(max_novelty, 1e-6), 0.1, 1.0)
            )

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
