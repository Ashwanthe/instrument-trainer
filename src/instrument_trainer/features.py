"""Pitch and loudness extraction.

Both features are computed at the model's frame rate: one value every ``hop``
samples, ``len(audio) // hop`` frames in total.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import median_filter

DB_FLOOR = -80.0
VOICED_CONFIDENCE = 0.5


def _frames(audio: np.ndarray, frame_len: int, hop: int, n_frames: int) -> np.ndarray:
    """Overlapping frames, frame ``i`` roughly centred on sample ``i * hop``."""
    padded = np.pad(audio, (frame_len // 2, frame_len))
    return sliding_window_view(padded, frame_len)[::hop][:n_frames]


def estimate_f0(
    audio: np.ndarray,
    sample_rate: int,
    hop: int,
    fmin: float = 50.0,
    fmax: float = 2000.0,
    window: int = 1024,
    threshold: float = 0.15,
    batch_frames: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate fundamental frequency with the YIN algorithm.

    Returns ``(f0_hz, confidence)``; confidence is in [0, 1] and is low for
    silent, noisy or polyphonic frames.
    """
    n_frames = audio.size // hop
    f0 = np.zeros(n_frames, dtype=np.float32)
    confidence = np.zeros(n_frames, dtype=np.float32)
    if n_frames == 0:
        return f0, confidence

    tau_min = max(int(sample_rate / fmax), 2)
    tau_max = int(np.ceil(sample_rate / fmin))
    max_lag = tau_max + 1
    frame_len = window + max_lag
    n_fft = 1 << int(np.ceil(np.log2(frame_len + window)))
    frames = _frames(audio.astype(np.float64), frame_len, hop, n_frames)
    lags = np.arange(1, max_lag + 1)

    for start in range(0, n_frames, batch_frames):
        x = frames[start : start + batch_frames]
        # Difference function d(tau) = sum_j (x[j] - x[j + tau])^2 over a fixed window.
        spectrum = np.fft.rfft(x, n_fft)
        head = np.fft.rfft(x[:, :window], n_fft)
        corr = np.fft.irfft(spectrum * np.conj(head), n_fft)[:, : max_lag + 1]
        cumulative = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x * x, axis=1)], axis=1)
        energy = cumulative[:, window : window + max_lag + 1] - cumulative[:, : max_lag + 1]
        diff = np.maximum(energy[:, :1] + energy - 2.0 * corr, 0.0)
        # Cumulative mean normalised difference.
        cmnd = np.ones_like(diff)
        cmnd[:, 1:] = diff[:, 1:] * lags / (np.cumsum(diff[:, 1:], axis=1) + 1e-12)

        search = cmnd[:, tau_min : tau_max + 1]
        before = cmnd[:, tau_min - 1 : tau_max]
        after = cmnd[:, tau_min + 1 : tau_max + 2]
        dips = (search < threshold) & (search <= before) & (search <= after)
        tau = np.where(dips.any(axis=1), dips.argmax(axis=1), search.argmin(axis=1)) + tau_min

        rows = np.arange(x.shape[0])
        a, b, c = cmnd[rows, tau - 1], cmnd[rows, tau], cmnd[rows, tau + 1]
        curvature = a - 2.0 * b + c
        offset = np.where(np.abs(curvature) > 1e-12, 0.5 * (a - c) / (curvature + 1e-30), 0.0)
        offset = np.clip(offset, -1.0, 1.0)

        silent = energy[:, 0] < 1e-8 * window
        f0[start : start + x.shape[0]] = sample_rate / (tau + offset)
        confidence[start : start + x.shape[0]] = np.where(silent, 0.0, np.clip(1.0 - b, 0.0, 1.0))

    return f0, confidence


def fill_unvoiced(f0: np.ndarray, confidence: np.ndarray, default_hz: float = 220.0) -> np.ndarray:
    """Smooth the pitch track and bridge unvoiced gaps by interpolation.

    The synthesiser needs a pitch at every frame, even where nothing is being
    played, so gaps are filled in log-frequency from their voiced neighbours.
    """
    if f0.size == 0:
        return f0
    voiced = confidence >= VOICED_CONFIDENCE
    if not voiced.any():
        return np.full_like(f0, default_hz)
    smoothed = median_filter(f0, size=5, mode="nearest")
    index = np.arange(f0.size)
    filled = np.interp(index, index[voiced], np.log(smoothed[voiced]))
    return np.exp(filled).astype(np.float32)


def _a_weighting_db(frequencies: np.ndarray) -> np.ndarray:
    f2 = np.maximum(frequencies, 1e-6) ** 2
    ra = (12194.0**2 * f2**2) / (
        (f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194.0**2)
    )
    return np.maximum(20.0 * np.log10(ra) + 2.0, DB_FLOOR)


def compute_loudness(
    audio: np.ndarray, sample_rate: int, hop: int, n_fft: int = 1024
) -> np.ndarray:
    """A-weighted loudness per frame, scaled so 0 is silence (-80 dB) and 1 is 0 dB."""
    n_frames = audio.size // hop
    if n_frames == 0:
        return np.zeros(0, dtype=np.float32)
    window = np.hanning(n_fft)
    frames = _frames(audio.astype(np.float64), n_fft, hop, n_frames)
    weights = 10.0 ** (_a_weighting_db(np.fft.rfftfreq(n_fft, 1.0 / sample_rate)) / 10.0)
    power = np.empty(n_frames)
    for start in range(0, n_frames, 4096):
        spectrum = np.abs(np.fft.rfft(frames[start : start + 4096] * window, axis=1)) ** 2
        power[start : start + 4096] = (spectrum * weights).sum(axis=1)
    power /= (n_fft / 2.0) * np.sum(window**2)
    db = 10.0 * np.log10(np.maximum(power, 1e-12))
    return np.clip((db - DB_FLOOR) / -DB_FLOOR, 0.0, 1.0).astype(np.float32)


def extract_features(
    audio: np.ndarray, sample_rate: int, hop: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(f0, loudness, confidence)`` for audio whose length is a multiple of ``hop``."""
    raw_f0, confidence = estimate_f0(audio, sample_rate, hop)
    return fill_unvoiced(raw_f0, confidence), compute_loudness(audio, sample_rate, hop), confidence
