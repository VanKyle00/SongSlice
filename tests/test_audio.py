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
