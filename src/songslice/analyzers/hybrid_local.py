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

        # silhouette_samples requires strictly n_labels < n_samples, so cap k at n_segments - 1.
        max_k = min(self.config.max_groups, n_segments - 1)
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
            # silhouette_samples requires n_labels < n_samples strictly.
            if len(set(labels)) >= n_segments:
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
