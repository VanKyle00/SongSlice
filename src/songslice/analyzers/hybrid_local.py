from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any

import librosa
import numpy as np
from scipy.signal import find_peaks

from sklearn.cluster import KMeans

from songslice.analyzers.base import AnalyzerConfig
from songslice.models import Section, SectionTimeline


logger = logging.getLogger(__name__)

# Affinity at or above this is treated as "same group" in the 2-segment case,
# where the eigengap heuristic is undefined.
_GROUP_AFFINITY_FLOOR = 0.5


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
    chroma_beat: np.ndarray       # (12, n_segments)
    mfcc_beat: np.ndarray         # (12, n_segments)
    rms_beat: np.ndarray          # (1,  n_segments)
    centroid_beat: np.ndarray     # (1,  n_segments)
    harmonic_rms_beat: np.ndarray # (1,  n_segments) — voice-activity proxy
    frame_times: np.ndarray       # seconds, length n_segments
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
                "harmonic_similarity_threshold": self.config.harmonic_similarity_threshold,
                "timbral_similarity_threshold": self.config.timbral_similarity_threshold,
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
        sections = self._merge_adjacent_duplicates(sections)
        sections = self._apply_intro_label(sections, features)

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
        rms = librosa.feature.rms(y=audio, hop_length=hop)
        centroid = librosa.feature.spectral_centroid(y=audio, sr=sr, hop_length=hop)
        # Harmonic RMS as a proxy for voice/melodic activity. After HPSS the
        # harmonic component carries vocals and pitched instruments while
        # transients (drums) live in the percussive component. Energy here
        # tracks vocal presence and register changes.
        harmonic_rms = librosa.feature.rms(y=harmonic, hop_length=hop)

        # Align lengths: librosa features can be one frame off depending on input length.
        n_raw = min(
            chroma.shape[1],
            mfcc.shape[1],
            rms.shape[1],
            centroid.shape[1],
            harmonic_rms.shape[1],
        )
        chroma = chroma[:, :n_raw]
        mfcc = mfcc[:, :n_raw]
        rms = rms[:, :n_raw]
        centroid = centroid[:, :n_raw]
        harmonic_rms = harmonic_rms[:, :n_raw]

        beat = self._track_beats(percussive, sr, hop, n_frames=n_raw)

        if beat.use_beat_sync:
            chroma_beat = librosa.util.sync(chroma, beat.beat_frames, aggregate=np.median)
            mfcc_beat = librosa.util.sync(mfcc, beat.beat_frames, aggregate=np.median)
            rms_beat = librosa.util.sync(rms, beat.beat_frames, aggregate=np.median)
            centroid_beat = librosa.util.sync(centroid, beat.beat_frames, aggregate=np.median)
            harmonic_rms_beat = librosa.util.sync(
                harmonic_rms, beat.beat_frames, aggregate=np.median
            )
            # librosa.util.sync with pad=True (the default) emits one column per segment
            # between [0, beat_frames[0], beat_frames[1], ..., beat_frames[-1], n_frames].
            # frame_times are the midpoints of those segments.
            boundary_frames = np.concatenate(
                ([0], beat.beat_frames, [n_raw])
            ).astype(int)
            boundary_times = librosa.frames_to_time(boundary_frames, sr=sr, hop_length=hop)
            frame_times = (boundary_times[:-1] + boundary_times[1:]) / 2.0
            if frame_times.shape[0] != chroma_beat.shape[1]:
                # Defensive: librosa version differences. Truncate to whichever is shorter.
                n = min(
                    frame_times.shape[0],
                    chroma_beat.shape[1],
                    mfcc_beat.shape[1],
                    rms_beat.shape[1],
                    centroid_beat.shape[1],
                    harmonic_rms_beat.shape[1],
                )
                frame_times = frame_times[:n]
                chroma_beat = chroma_beat[:, :n]
                mfcc_beat = mfcc_beat[:, :n]
                rms_beat = rms_beat[:, :n]
                centroid_beat = centroid_beat[:, :n]
                harmonic_rms_beat = harmonic_rms_beat[:, :n]
        else:
            chroma_beat = chroma
            mfcc_beat = mfcc
            rms_beat = rms
            centroid_beat = centroid
            harmonic_rms_beat = harmonic_rms
            frame_times = librosa.frames_to_time(np.arange(n_raw), sr=sr, hop_length=hop)

        return _Features(
            chroma_beat=chroma_beat,
            mfcc_beat=mfcc_beat,
            rms_beat=rms_beat,
            centroid_beat=centroid_beat,
            harmonic_rms_beat=harmonic_rms_beat,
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

        # Vocal-change boost: a boundary where harmonic (voice-bearing) energy
        # shifts substantially before vs after is more likely a real section
        # change than a boundary where the harmonic content is continuous
        # (e.g. a drum entry over sustained vocals).
        vocal_change = self._vocal_change_at_peaks(features, peak_indexes, n_frames)
        max_change = float(np.max(vocal_change)) if vocal_change.size else 1.0
        if max_change <= 0:
            max_change = 1.0
        boosted_score = np.array(
            [
                novelty[idx] * (1.0 + 0.6 * vocal_change[k] / max_change)
                for k, idx in enumerate(peak_indexes)
            ]
        )
        ranked = sorted(
            range(len(peak_indexes)),
            key=lambda k: boosted_score[k],
            reverse=True,
        )
        ranked_indexes = [peak_indexes[k] for k in ranked]

        selected_times: list[float] = []
        for idx in ranked_indexes:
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

    def _vocal_change_at_peaks(
        self,
        features: _Features,
        peak_indexes: list[int],
        n_frames: int,
    ) -> np.ndarray:
        """For each candidate peak, compute the absolute log-energy difference
        of the harmonic component before vs after the peak. Boundaries where
        vocals enter, leave, or shift register score higher; boundaries where
        vocals continue unchanged score near zero.

        We use log RMS so a 2x energy change registers the same magnitude
        whether the absolute level is low or high.
        """
        if not peak_indexes:
            return np.zeros(0, dtype=float)
        harmonic_rms = features.harmonic_rms_beat[0]
        if harmonic_rms.size == 0:
            return np.zeros(len(peak_indexes), dtype=float)
        log_rms = np.log(np.maximum(harmonic_rms, 1e-8))
        # Window: roughly the time of a phrase, capped to a fraction of the
        # track so very short songs still work.
        window = max(2, min(int(0.25 * n_frames), 16))
        out = np.zeros(len(peak_indexes), dtype=float)
        for k, idx in enumerate(peak_indexes):
            lo = max(0, idx - window)
            hi = min(n_frames, idx + window)
            if idx - lo < 1 or hi - idx < 1:
                continue
            before = log_rms[lo:idx]
            after = log_rms[idx:hi]
            out[k] = float(abs(after.mean() - before.mean()))
        return out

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

    def _segment_blocks(
        self,
        features: _Features,
        boundaries: list[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (harmonic_blocks, timbral_blocks) for each segment.

        harmonic_block: chroma mean (12) + chroma std (12) = 24 dims.
        timbral_block:  mfcc mean (12) + mfcc std (12) +
                        log-rms mean (1) + log-rms std (1) +
                        centroid mean (1) + centroid std (1) = 28 dims.
        """
        frame_times = features.frame_times
        log_rms = np.log(np.maximum(features.rms_beat, 1e-8))
        log_centroid = np.log(np.maximum(features.centroid_beat, 1e-8))

        harmonic_blocks: list[np.ndarray] = []
        timbral_blocks: list[np.ndarray] = []

        for start, end in zip(boundaries, boundaries[1:]):
            mask = (frame_times >= start) & (frame_times < end)
            if not np.any(mask):
                nearest = int(np.argmin(np.abs(frame_times - start)))
                mask = np.zeros_like(frame_times, dtype=bool)
                mask[nearest] = True

            chroma_seg = features.chroma_beat[:, mask]
            mfcc_seg = features.mfcc_beat[:, mask]
            rms_seg = log_rms[:, mask]
            centroid_seg = log_centroid[:, mask]

            harmonic = np.concatenate(
                [chroma_seg.mean(axis=1), chroma_seg.std(axis=1)]
            )
            timbral = np.concatenate(
                [
                    mfcc_seg.mean(axis=1),
                    mfcc_seg.std(axis=1),
                    rms_seg.mean(axis=1),
                    rms_seg.std(axis=1),
                    centroid_seg.mean(axis=1),
                    centroid_seg.std(axis=1),
                ]
            )
            harmonic_blocks.append(harmonic)
            timbral_blocks.append(timbral)

        return np.vstack(harmonic_blocks), np.vstack(timbral_blocks)

    def _cosine_similarity_matrix(self, vectors: np.ndarray) -> np.ndarray:
        # Subtract the per-feature mean across segments. Without this, MFCC and
        # chroma share a large song-level DC offset that crams off-diagonal
        # cosines into a narrow band near 1, so segments look spuriously
        # similar. Centering turns cosine into Pearson correlation between
        # segments and spreads the dynamic range over the full [-1, 1].
        if vectors.shape[0] >= 2:
            centered = vectors - vectors.mean(axis=0, keepdims=True)
        else:
            centered = vectors
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        normalized = centered / np.maximum(norms, 1e-9)
        sim = normalized @ normalized.T
        return np.clip(sim, -1.0, 1.0)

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
            # Use the LAST occurrence of the maximum gap so that ties (which
            # arise when disconnected singletons produce equal-size gaps at both
            # ends of the spectrum) resolve toward more clusters rather than fewer.
            k = (len(gaps) - int(np.argmax(gaps[::-1]))) if gaps.size else 1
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

    def _assign_labels(
        self,
        harmonic_blocks: np.ndarray,
        timbral_blocks: np.ndarray,
    ) -> tuple[list[str], list[float]]:
        n = harmonic_blocks.shape[0]
        if n < 2:
            return ["A"], [0.7]

        harm_sim = self._cosine_similarity_matrix(harmonic_blocks)
        timb_sim = self._cosine_similarity_matrix(timbral_blocks)
        groups, combined = self._group_segments(harm_sim, timb_sim)

        # Segment -> group index.
        segment_to_group: dict[int, int] = {}
        for gid, members in enumerate(groups):
            for member in members:
                segment_to_group[member] = gid

        # Letter assignment in temporal order.
        next_letter_index = 0
        group_letter: dict[int, str] = {}
        labels: list[str] = []
        for i in range(n):
            gid = segment_to_group[i]
            if gid not in group_letter:
                group_letter[gid] = _letter(next_letter_index)
                next_letter_index += 1
            labels.append(group_letter[gid])

        # Per-segment group confidence.
        confidences: list[float] = []
        for i in range(n):
            group = groups[segment_to_group[i]]
            if len(group) > 1:
                others = [j for j in group if j != i]
                # Worst combined score within the group: honest about marginal fits.
                confidences.append(float(min(combined[i, j] for j in others)))
            else:
                others = [j for j in range(n) if j != i]
                if not others:
                    confidences.append(0.7)
                else:
                    # Singleton confidence: how clearly distinct from everything else.
                    confidences.append(float(1.0 - max(combined[i, j] for j in others)))

        return labels, [float(np.clip(c, 0.0, 1.0)) for c in confidences]

    def _apply_intro_label(
        self, sections: list[Section], features: _Features
    ) -> list[Section]:
        """Relabel the first section ``Intro`` when it's an instrumental lead-in
        followed by a vocal section.

        We use two signals together:

        1. **MFCC mid-coefficient variability** as a proxy for vocals. Voices
           wiggle the spectral envelope as syllables change; instruments
           (synth pads, sustained chords, drones) hold steadier. So a section
           with notably lower MFCC[2..5] std than the next section is
           comparatively more instrumental.

        2. **Cross-section feature difference.** If section 0 and section 1
           are already similar (the main song is just continuing), we don't
           rebrand the opener — there's no clear instrumental→vocal step.
        """
        if len(sections) < 2:
            return sections

        frame_times = features.frame_times
        mfcc = features.mfcc_beat  # (12, n_segments)

        def section_mfcc_variability(start: float, end: float) -> float:
            mask = (frame_times >= start) & (frame_times < end)
            if not np.any(mask) or int(mask.sum()) < 2:
                return 0.0
            # Per-coefficient std across the section's beat frames, averaged
            # over the mid-formant MFCC dims (1..5 of the mfcc[1:] block,
            # which were the original 2..6 MFCC coefficients). Voice activity
            # tends to live there.
            return float(mfcc[1:5, mask].std(axis=1).mean())

        first_var = section_mfcc_variability(
            sections[0].start_seconds, sections[0].end_seconds
        )
        second_var = section_mfcc_variability(
            sections[1].start_seconds, sections[1].end_seconds
        )

        # Need section 1 to be NOTABLY less spectrally active than section 2.
        # A small relative gap can come from noise alone, so require a clear
        # ratio.
        if second_var <= 0 or first_var / max(second_var, 1e-8) > 0.75:
            return sections

        # Also require that the two sections are feature-different on at least
        # one axis. Otherwise the song just continues and there's no obvious
        # instrumental→vocal step.
        boundaries = [s.start_seconds for s in sections] + [sections[-1].end_seconds]
        harm_blocks, timb_blocks = self._segment_blocks(features, boundaries)
        harm_sim = self._cosine_similarity_matrix(harm_blocks)
        timb_sim = self._cosine_similarity_matrix(timb_blocks)
        if harm_sim[0, 1] > 0.5 and timb_sim[0, 1] > 0.5:
            return sections

        new_first = replace(sections[0], label="Intro")
        return [new_first, *sections[1:]]

    def _merge_adjacent_duplicates(self, sections: list[Section]) -> list[Section]:
        """Collapse consecutive sections that share a label into one section.

        The internal boundary disappears; the merged section spans both. The
        surviving end boundary's confidence and beat-snap flag are kept (that
        boundary still exists in the output). Group confidence is averaged
        across the merged segments because they were placed in the same group
        by the analyzer.
        """
        if len(sections) <= 1:
            return list(sections)

        merged: list[Section] = [sections[0]]
        for section in sections[1:]:
            prev = merged[-1]
            if prev.label == section.label:
                merged[-1] = replace(
                    prev,
                    end_seconds=section.end_seconds,
                    boundary_confidence=section.boundary_confidence,
                    group_confidence=round(
                        (prev.group_confidence + section.group_confidence) / 2.0, 4
                    ),
                    snapped_to_beat=section.snapped_to_beat,
                )
            else:
                merged.append(section)

        return [replace(s, index=i + 1) for i, s in enumerate(merged)]

    def _build_sections(
        self,
        features: _Features,
        boundaries: list[float],
        snapped_flags: dict[float, bool | None],
        boundary_confidences: dict[float, float],
        duration: float,
    ) -> list[Section]:
        n_segments = len(boundaries) - 1
        harmonic_blocks, timbral_blocks = self._segment_blocks(features, boundaries)
        labels, group_confidences = self._assign_labels(harmonic_blocks, timbral_blocks)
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
