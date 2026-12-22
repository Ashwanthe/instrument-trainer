from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

SAMPLE_RATE = 16000


def tone(frequency: float, seconds: float, harmonics: int = 6, level: float = 0.3) -> np.ndarray:
    """A bright, steady test note with a short fade in and out."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    wave = sum(np.sin(2 * np.pi * frequency * k * t) / k for k in range(1, harmonics + 1))
    fade = np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.02)
    return (level * wave / np.abs(wave).max() * fade).astype(np.float32)


@pytest.fixture
def recordings(tmp_path):
    """A folder of three short synthetic 'instrument' recordings."""
    folder = tmp_path / "recordings"
    folder.mkdir()
    for index, notes in enumerate([(220, 277, 330), (330, 440, 392), (262, 294, 349)]):
        audio = np.concatenate([tone(f, 0.5) for f in notes])
        sf.write(folder / f"take {index}.wav", audio, SAMPLE_RATE)
    return folder
