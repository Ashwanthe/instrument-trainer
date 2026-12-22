from __future__ import annotations

import numpy as np
import pytest
import torch

from instrument_trainer.features import estimate_f0
from instrument_trainer.model import (
    InstrumentModel,
    ModelConfig,
    MultiScaleSpectralLoss,
    harmonic_synth,
    noise_synth,
)

SMALL = ModelConfig(hidden_size=32, n_harmonics=16)


def test_forward_shape_and_gradients():
    model = InstrumentModel(SMALL)
    f0 = torch.full((2, 50), 220.0)
    loudness = torch.full((2, 50), 0.6)
    audio = model(f0, loudness)
    assert audio.shape == (2, 50 * SMALL.hop_size)
    assert torch.isfinite(audio).all()

    loss = MultiScaleSpectralLoss()(audio, torch.zeros_like(audio))
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert model.harmonic_head.weight.grad.abs().sum() > 0
    assert model.noise_head.weight.grad.abs().sum() > 0


def test_harmonic_synth_plays_the_requested_pitch():
    frames = 250
    f0 = torch.full((1, frames), 330.0)
    amplitude = torch.full((1, frames), 0.5)
    distribution = torch.ones(1, frames, 8)
    audio = harmonic_synth(f0, amplitude, distribution, 16000, 64).squeeze(0).numpy()
    estimated, _ = estimate_f0(audio, 16000, 64)
    assert np.median(estimated) == pytest.approx(330.0, rel=0.01)
    assert np.abs(audio).max() <= 0.5 + 1e-4


def test_harmonics_above_nyquist_are_silent():
    frames = 20
    f0 = torch.full((1, frames), 9000.0)  # even the fundamental is above 8 kHz
    audio = harmonic_synth(f0, torch.ones(1, frames), torch.ones(1, frames, 4), 16000, 64)
    assert audio.abs().max() < 1e-4


def test_noise_synth_follows_its_gain():
    quiet = noise_synth(torch.full((1, 40, 65), 0.01), 64)
    loud = noise_synth(torch.full((1, 40, 65), 1.0), 64)
    assert quiet.shape == loud.shape == (1, 40 * 64)
    assert loud.std().item() == pytest.approx(100 * quiet.std().item(), rel=0.2)


def test_spectral_loss_is_zero_for_identical_audio_and_grows_with_difference():
    criterion = MultiScaleSpectralLoss()
    audio = torch.randn(1, 8000) * 0.1
    assert criterion(audio, audio).item() == pytest.approx(0.0, abs=1e-6)
    assert criterion(audio, audio * 0.5) < criterion(audio, torch.zeros_like(audio))


def test_config_rejects_mismatched_noise_bands():
    with pytest.raises(ValueError):
        ModelConfig(hop_size=64, n_noise_bands=40)
