"""Using a trained model: timbre transfer and a quick audible demo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from instrument_trainer.audio import pad_to_multiple
from instrument_trainer.dataset import ACTIVE_LOUDNESS
from instrument_trainer.features import VOICED_CONFIDENCE, extract_features
from instrument_trainer.model import InstrumentModel, ModelConfig
from instrument_trainer.train import load_checkpoint, pick_device


def load_model(
    checkpoint: str | Path, device: str = "auto"
) -> tuple[InstrumentModel, dict, torch.device]:
    """Load a checkpoint file (or run folder). Returns ``(model, stats, device)``."""
    torch_device = pick_device(device)
    data = load_checkpoint(checkpoint, torch_device)
    model = InstrumentModel(ModelConfig(**data["model_config"])).to(torch_device)
    model.load_state_dict(data["model_state"])
    model.eval()
    return model, data["stats"], torch_device


def render(model: InstrumentModel, f0: np.ndarray, loudness: np.ndarray) -> np.ndarray:
    """Render audio from per-frame pitch (Hz) and loudness (0-1) tracks."""
    device = next(model.parameters()).device
    with torch.no_grad():
        audio = model(
            torch.from_numpy(f0.astype(np.float32)).unsqueeze(0).to(device),
            torch.from_numpy(loudness.astype(np.float32)).unsqueeze(0).to(device),
        )
    return audio.squeeze(0).cpu().numpy()


def transfer(
    model: InstrumentModel,
    stats: dict,
    audio: np.ndarray,
    pitch_shift: float | str = "auto",
    match_loudness: bool = True,
) -> tuple[np.ndarray, dict]:
    """Re-play ``audio`` (a monophonic performance) with the trained instrument.

    ``pitch_shift`` is in semitones, or ``"auto"`` to move the performance by
    whole octaves into the range the instrument was trained on. Returns the new
    audio and a dict describing the adjustments that were applied.
    """
    config = model.config
    padded = pad_to_multiple(audio.astype(np.float32), config.hop_size)
    f0, loudness, confidence = extract_features(padded, config.sample_rate, config.hop_size)

    active = loudness >= ACTIVE_LOUDNESS
    voiced = (confidence >= VOICED_CONFIDENCE) & active
    semitones = 0.0
    if pitch_shift == "auto":
        if voiced.any():
            octaves = np.log2(stats["f0_median"] / float(np.median(f0[voiced])))
            semitones = 12.0 * float(np.round(octaves))
    else:
        semitones = float(pitch_shift)
    f0 = f0 * 2.0 ** (semitones / 12.0)

    loudness_offset = 0.0
    if match_loudness and active.any():
        loudness_offset = float(stats["loudness_mean"] - loudness[active].mean())
        loudness = np.clip(loudness + loudness_offset, 0.0, 1.0)

    output = render(model, f0, loudness)[: audio.size]
    return output, {
        "pitch_shift_semitones": semitones,
        "loudness_offset_db": round(loudness_offset * 80.0, 1),
        "voiced_fraction": round(float(voiced.mean()), 3) if voiced.size else 0.0,
    }


def demo(model: InstrumentModel, stats: dict, note_seconds: float = 0.6) -> np.ndarray:
    """Play a major scale in the middle of the instrument's range."""
    config = model.config
    frames_per_note = max(int(note_seconds * config.sample_rate / config.hop_size), 8)
    middle = round(69.0 + 12.0 * np.log2(stats["f0_median"] / 440.0))
    level = float(stats["loudness_mean"])

    release = max(frames_per_note // 6, 1)
    envelope = np.full(frames_per_note, level)
    envelope[: min(4, frames_per_note)] = np.linspace(0.2, level, min(4, frames_per_note))
    envelope[-release:] = np.linspace(level, 0.1, release)

    f0, loudness = [], []
    for step in (0, 2, 4, 5, 7, 9, 11, 12):
        note = middle - 6 + step
        f0.append(np.full(frames_per_note, 440.0 * 2.0 ** ((note - 69) / 12.0)))
        loudness.append(envelope)
    return render(model, np.concatenate(f0), np.concatenate(loudness))
