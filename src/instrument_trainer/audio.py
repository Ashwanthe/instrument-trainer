"""Reading, writing and basic clean-up of audio files."""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif"}


def find_audio_files(root: str | Path) -> list[Path]:
    """Return every audio file under ``root`` (or ``root`` itself), sorted."""
    root = Path(root)
    if root.is_file():
        return [root]
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return audio.astype(np.float32, copy=False)
    divisor = gcd(source_rate, target_rate)
    out = resample_poly(audio, target_rate // divisor, source_rate // divisor)
    return out.astype(np.float32)


def load_audio(path: str | Path, sample_rate: int) -> np.ndarray:
    """Load a file as mono float32 at ``sample_rate``."""
    data, source_rate = sf.read(str(path), dtype="float32", always_2d=True)
    return resample(data.mean(axis=1), source_rate, sample_rate)


def save_audio(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(audio, -1.0, 1.0).astype(np.float32), sample_rate)


def trim_silence(
    audio: np.ndarray, sample_rate: int, threshold_db: float = -50.0, margin_seconds: float = 0.1
) -> np.ndarray:
    """Cut leading and trailing silence, keeping a small margin."""
    if audio.size == 0:
        return audio
    threshold = 10.0 ** (threshold_db / 20.0)
    loud = np.flatnonzero(np.abs(audio) > threshold)
    if loud.size == 0:
        return audio[:0]
    margin = int(margin_seconds * sample_rate)
    start = max(int(loud[0]) - margin, 0)
    end = min(int(loud[-1]) + margin + 1, audio.size)
    return audio[start:end]


def pad_to_multiple(audio: np.ndarray, multiple: int, minimum: int = 0) -> np.ndarray:
    """Zero-pad so the length is a multiple of ``multiple`` and at least ``minimum``."""
    target = max(int(np.ceil(audio.size / multiple)) * multiple, minimum)
    target = int(np.ceil(target / multiple)) * multiple
    if target == audio.size:
        return audio
    return np.pad(audio, (0, target - audio.size))
