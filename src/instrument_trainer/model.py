"""The instrument model: a small network driving a differentiable synthesiser.

The design follows DDSP (Engel et al., 2020). A recurrent network reads pitch
and loudness and predicts, for every frame, how loud each harmonic of the note
should be and how to colour a layer of noise. A harmonic oscillator bank and a
noise filter turn those predictions into audio. Because the synthesiser already
knows how to make pitched sound, the network only has to learn the timbre,
which is why a few minutes of recordings are enough.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class ModelConfig:
    sample_rate: int = 16000
    hop_size: int = 64
    hidden_size: int = 256
    n_harmonics: int = 64
    n_noise_bands: int = 65

    def __post_init__(self) -> None:
        noise_fft = 2 * (self.n_noise_bands - 1)
        if noise_fft < 2 * self.hop_size or noise_fft % self.hop_size:
            raise ValueError(
                "n_noise_bands must be 1 + a multiple of hop_size "
                f"(got {self.n_noise_bands} bands for hop {self.hop_size})"
            )

    def to_dict(self) -> dict:
        return asdict(self)


def hz_to_unit(f0: torch.Tensor) -> torch.Tensor:
    """Map frequency to roughly [0, 1] on a musical (MIDI) scale."""
    return (69.0 + 12.0 * torch.log2(torch.clamp(f0, min=1.0) / 440.0)) / 127.0


def scale_fn(x: torch.Tensor) -> torch.Tensor:
    """Positive output with a wide dynamic range, as used in DDSP."""
    return 2.0 * torch.sigmoid(x) ** math.log(10.0) + 1e-7


def upsample(x: torch.Tensor, hop: int) -> torch.Tensor:
    """Linearly interpolate ``[batch, frames]`` to ``[batch, frames * hop]``."""
    return F.interpolate(
        x.unsqueeze(1), size=x.shape[-1] * hop, mode="linear", align_corners=False
    ).squeeze(1)


def harmonic_synth(
    f0: torch.Tensor,
    amplitude: torch.Tensor,
    distribution: torch.Tensor,
    sample_rate: int,
    hop: int,
) -> torch.Tensor:
    """Sum of sinusoids at integer multiples of ``f0``.

    ``f0`` and ``amplitude`` are ``[batch, frames]``; ``distribution`` is
    ``[batch, frames, harmonics]``. Harmonics above Nyquist are silenced.
    """
    n_harmonics = distribution.shape[-1]
    numbers = torch.arange(1, n_harmonics + 1, device=f0.device, dtype=f0.dtype)
    audible = (f0.unsqueeze(-1) * numbers < sample_rate / 2.0).to(distribution.dtype)
    distribution = distribution * audible
    distribution = distribution / (distribution.sum(dim=-1, keepdim=True) + 1e-7)
    amplitudes = amplitude.unsqueeze(-1) * distribution

    # Accumulate phase in cycles at double precision so long clips stay in tune.
    precise = torch.float32 if f0.device.type == "mps" else torch.float64
    cycles = torch.cumsum(upsample(f0, hop).to(precise) / sample_rate, dim=1) % 1.0
    phase = (2.0 * math.pi * cycles).to(f0.dtype)

    audio = torch.zeros_like(phase)
    for index in range(n_harmonics):
        audio = audio + torch.sin(phase * (index + 1)) * upsample(amplitudes[..., index], hop)
    return audio


def noise_synth(magnitudes: torch.Tensor, hop: int) -> torch.Tensor:
    """White noise shaped by a time-varying filter.

    ``magnitudes`` is ``[batch, frames, bands]``; the filter is applied by
    scaling the noise's short-time spectrum frame by frame.
    """
    batch, frames, bands = magnitudes.shape
    n_fft = 2 * (bands - 1)
    n_samples = frames * hop
    window = torch.hann_window(n_fft, device=magnitudes.device, dtype=magnitudes.dtype)
    noise = torch.rand(batch, n_samples, device=magnitudes.device, dtype=magnitudes.dtype)
    spectrum = torch.stft(
        noise * 2.0 - 1.0, n_fft, hop_length=hop, window=window, return_complex=True
    )
    gains = magnitudes.transpose(1, 2)
    gains = torch.cat([gains, gains[..., -1:]], dim=-1)  # the STFT has one extra frame
    return torch.istft(spectrum * gains, n_fft, hop_length=hop, window=window, length=n_samples)


class _MLP(nn.Sequential):
    def __init__(self, in_size: int, hidden_size: int, layers: int = 3):
        blocks: list[nn.Module] = []
        for index in range(layers):
            blocks += [
                nn.Linear(in_size if index == 0 else hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.LeakyReLU(),
            ]
        super().__init__(*blocks)


class InstrumentModel(nn.Module):
    """Predicts synthesiser controls from pitch and loudness, then renders audio."""

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        hidden = self.config.hidden_size
        self.f0_mlp = _MLP(1, hidden)
        self.loudness_mlp = _MLP(1, hidden)
        self.gru = nn.GRU(2 * hidden, hidden, batch_first=True)
        self.out_mlp = _MLP(hidden + 2, hidden)
        self.harmonic_head = nn.Linear(hidden, self.config.n_harmonics + 1)
        self.noise_head = nn.Linear(hidden, self.config.n_noise_bands)
        nn.init.constant_(self.noise_head.bias, -5.0)  # start with the noise layer quiet

    def controls(
        self, f0: torch.Tensor, loudness: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(amplitude, harmonic_distribution, noise_magnitudes)`` per frame."""
        pitch = hz_to_unit(f0).unsqueeze(-1)
        level = loudness.unsqueeze(-1)
        hidden = torch.cat([self.f0_mlp(pitch), self.loudness_mlp(level)], dim=-1)
        hidden, _ = self.gru(hidden)
        hidden = self.out_mlp(torch.cat([hidden, pitch, level], dim=-1))
        harmonic = scale_fn(self.harmonic_head(hidden))
        return harmonic[..., 0], harmonic[..., 1:], scale_fn(self.noise_head(hidden))

    def forward(self, f0: torch.Tensor, loudness: torch.Tensor) -> torch.Tensor:
        """Render audio ``[batch, frames * hop_size]`` from ``[batch, frames]`` controls."""
        amplitude, distribution, noise_magnitudes = self.controls(f0, loudness)
        config = self.config
        harmonic = harmonic_synth(f0, amplitude, distribution, config.sample_rate, config.hop_size)
        return harmonic + noise_synth(noise_magnitudes, config.hop_size)


class MultiScaleSpectralLoss(nn.Module):
    """Compares spectrograms at several resolutions (magnitude and log-magnitude)."""

    def __init__(self, fft_sizes: tuple[int, ...] = (2048, 1024, 512, 256, 128, 64)):
        super().__init__()
        self.fft_sizes = fft_sizes

    def forward(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = predicted.new_zeros(())
        for n_fft in self.fft_sizes:
            if predicted.shape[-1] < n_fft:
                continue
            window = torch.hann_window(n_fft, device=predicted.device, dtype=predicted.dtype)
            spectra = [
                torch.stft(
                    signal, n_fft, hop_length=n_fft // 4, window=window, return_complex=True
                ).abs()
                for signal in (predicted, target)
            ]
            loss = loss + F.l1_loss(spectra[0], spectra[1])
            loss = loss + F.l1_loss(torch.log(spectra[0] + 1e-5), torch.log(spectra[1] + 1e-5))
        return loss
