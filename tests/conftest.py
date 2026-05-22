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
