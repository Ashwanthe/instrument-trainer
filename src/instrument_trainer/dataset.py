"""Turning a folder of recordings into a training dataset, and sampling from it."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from instrument_trainer.audio import find_audio_files, load_audio, pad_to_multiple, trim_silence
from instrument_trainer.features import VOICED_CONFIDENCE, extract_features

MANIFEST_NAME = "manifest.json"
MIN_RECOMMENDED_SECONDS = 120.0
ACTIVE_LOUDNESS = 0.3  # about -56 dB: below this a frame counts as silence


class DatasetError(ValueError):
    """Raised when a dataset cannot be built or loaded."""


def _safe_stem(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", path.stem)[:60] or "recording"


def prepare_dataset(
    recordings: str | Path,
    output_dir: str | Path,
    sample_rate: int = 16000,
    hop_size: int = 64,
    normalize: bool = False,
    progress=lambda message: None,
) -> dict:
    """Analyse every recording under ``recordings`` and write a dataset folder.

    Each recording becomes one ``.npz`` file holding the audio and its pitch,
    loudness and pitch-confidence tracks. Returns the manifest that is also
    written to ``manifest.json``.
    """
    files = find_audio_files(recordings)
    if not files:
        raise DatasetError(f"No audio files found in {recordings}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    entries, skipped = [], []
    voiced_f0, active_loudness = [], []
    for index, path in enumerate(files):
        try:
            audio = load_audio(path, sample_rate)
        except Exception as error:  # unreadable or corrupt upload: report it, keep going
            skipped.append({"source": str(path), "reason": str(error)})
            progress(f"skipped {path.name}: {error}")
            continue
        audio = trim_silence(audio, sample_rate)
        if audio.size < sample_rate // 4:
            skipped.append({"source": str(path), "reason": "silent or shorter than 0.25 s"})
            progress(f"skipped {path.name}: silent or too short")
            continue
        if normalize:
            audio = audio * (0.89 / max(float(np.abs(audio).max()), 1e-9))
        audio = pad_to_multiple(audio, hop_size)
        f0, loudness, confidence = extract_features(audio, sample_rate, hop_size)

        voiced = confidence >= VOICED_CONFIDENCE
        active = loudness >= ACTIVE_LOUDNESS
        voiced_f0.append(f0[voiced & active])
        active_loudness.append(loudness[active])

        name = f"{index:04d}_{_safe_stem(path)}.npz"
        np.savez(
            output_dir / name,
            audio=audio.astype(np.float32),
            f0=f0,
            loudness=loudness,
            confidence=confidence,
        )
        seconds = audio.size / sample_rate
        entries.append(
            {
                "file": name,
                "source": path.name,
                "seconds": round(seconds, 3),
                "voiced_fraction": round(float(voiced.mean()), 3),
            }
        )
        progress(f"analysed {path.name} ({seconds:.1f} s)")

    if not entries:
        raise DatasetError("None of the recordings could be used; see the skipped list.")

    all_f0 = np.concatenate(voiced_f0)
    all_loudness = np.concatenate(active_loudness)
    total_seconds = sum(entry["seconds"] for entry in entries)
    voiced_fraction = float(
        sum(e["voiced_fraction"] * e["seconds"] for e in entries) / total_seconds
    )
    stats = {
        "total_seconds": round(total_seconds, 2),
        "voiced_fraction": round(voiced_fraction, 3),
        "f0_median": float(np.median(all_f0)) if all_f0.size else 220.0,
        "f0_low": float(np.percentile(all_f0, 2)) if all_f0.size else 110.0,
        "f0_high": float(np.percentile(all_f0, 98)) if all_f0.size else 440.0,
        "loudness_mean": float(all_loudness.mean()) if all_loudness.size else 0.5,
    }

    warnings = []
    if total_seconds < MIN_RECOMMENDED_SECONDS:
        warnings.append(
            f"Only {total_seconds:.0f} s of audio. The model will train, but "
            f"{MIN_RECOMMENDED_SECONDS / 60:.0f}+ minutes gives a much more convincing result."
        )
    if voiced_fraction < 0.4:
        warnings.append(
            f"A clear pitch was found in only {voiced_fraction:.0%} of the audio. This model "
            "expects one note at a time; chords, drums or noisy recordings will not train well."
        )

    manifest = {
        "format_version": 1,
        "sample_rate": sample_rate,
        "hop_size": hop_size,
        "recordings": entries,
        "skipped": skipped,
        "stats": stats,
        "warnings": warnings,
    }
    (output_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_manifest(dataset_dir: str | Path) -> dict:
    path = Path(dataset_dir) / MANIFEST_NAME
    if not path.is_file():
        raise DatasetError(
            f"{dataset_dir} is not a prepared dataset (no {MANIFEST_NAME}). "
            "Run `instrument-trainer prepare` first."
        )
    return json.loads(path.read_text())


@dataclass
class Recording:
    audio: np.ndarray
    f0: np.ndarray
    loudness: np.ndarray


class WindowSampler:
    """Draws random fixed-length training windows from a prepared dataset."""

    def __init__(self, dataset_dir: str | Path, window_frames: int, seed: int = 0):
        self.manifest = load_manifest(dataset_dir)
        self.hop = int(self.manifest["hop_size"])
        self.window_frames = window_frames
        self.rng = np.random.default_rng(seed)
        self.recordings: list[Recording] = []
        for entry in self.manifest["recordings"]:
            with np.load(Path(dataset_dir) / entry["file"]) as data:
                self.recordings.append(self._fit(data["audio"], data["f0"], data["loudness"]))
        lengths = np.array([r.f0.size for r in self.recordings], dtype=np.float64)
        self.weights = lengths / lengths.sum()

    def _fit(self, audio: np.ndarray, f0: np.ndarray, loudness: np.ndarray) -> Recording:
        """Pad recordings shorter than one window so they can still be used."""
        missing = self.window_frames - f0.size
        if missing > 0:
            audio = np.pad(audio, (0, missing * self.hop))
            f0 = np.pad(f0, (0, missing), mode="edge")
            loudness = np.pad(loudness, (0, missing))
        return Recording(audio, f0, loudness)

    def _window(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        for _ in range(8):  # prefer windows that actually contain playing
            recording = self.recordings[self.rng.choice(len(self.recordings), p=self.weights)]
            start = int(self.rng.integers(0, recording.f0.size - self.window_frames + 1))
            end = start + self.window_frames
            if recording.loudness[start:end].max() >= ACTIVE_LOUDNESS:
                break
        return (
            recording.audio[start * self.hop : end * self.hop],
            recording.f0[start:end],
            recording.loudness[start:end],
        )

    def batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(audio, f0, loudness)`` arrays with a leading batch dimension."""
        windows = [self._window() for _ in range(batch_size)]
        audio, f0, loudness = (np.stack(parts) for parts in zip(*windows, strict=True))
        return audio, f0, loudness
