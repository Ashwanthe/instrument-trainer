from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from conftest import SAMPLE_RATE, tone
from instrument_trainer.audio import load_audio, pad_to_multiple, trim_silence
from instrument_trainer.features import (
    compute_loudness,
    estimate_f0,
    extract_features,
    fill_unvoiced,
)

HOP = 64


@pytest.mark.parametrize("frequency", [82.4, 220.0, 440.0, 987.8])
def test_f0_matches_a_steady_note(frequency):
    f0, confidence = estimate_f0(tone(frequency, 1.0), SAMPLE_RATE, HOP)
    middle = slice(40, -40)  # ignore the fades at each end
    assert f0.size == SAMPLE_RATE // HOP
    assert np.median(f0[middle]) == pytest.approx(frequency, rel=0.01)
    assert confidence[middle].min() > 0.8


def test_f0_of_a_pure_sine():
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    f0, _ = estimate_f0(0.5 * np.sin(2 * np.pi * 330.0 * t), SAMPLE_RATE, HOP)
    assert np.median(f0) == pytest.approx(330.0, rel=0.005)


def test_silence_and_noise_are_not_confident():
    _, silent = estimate_f0(np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE, HOP)
    assert silent.max() == 0.0
    noise = np.random.default_rng(0).uniform(-0.3, 0.3, SAMPLE_RATE)
    _, noisy = estimate_f0(noise, SAMPLE_RATE, HOP)
    assert np.median(noisy) < 0.5


def test_fill_unvoiced_bridges_gaps():
    f0 = np.array([200.0, 200.0, 999.0, 999.0, 400.0, 400.0], dtype=np.float32)
    confidence = np.array([1, 1, 0, 0, 1, 1], dtype=np.float32)
    filled = fill_unvoiced(f0, confidence)
    assert filled[0] == pytest.approx(200.0) and filled[-1] == pytest.approx(400.0)
    assert 200.0 < filled[2] < filled[3] < 400.0
    assert np.all(fill_unvoiced(f0, np.zeros(6, dtype=np.float32)) == 220.0)


def test_loudness_tracks_level():
    quiet = compute_loudness(tone(440, 0.5, level=0.03), SAMPLE_RATE, HOP)
    loud = compute_loudness(tone(440, 0.5, level=0.3), SAMPLE_RATE, HOP)
    silent = compute_loudness(np.zeros(8000, dtype=np.float32), SAMPLE_RATE, HOP)
    middle = slice(20, -20)
    # 20 dB apart, on a scale where 80 dB spans 0..1
    assert np.median(loud[middle] - quiet[middle]) == pytest.approx(0.25, abs=0.01)
    assert silent.max() == 0.0
    assert 0.0 <= quiet.min() and loud.max() <= 1.0


def test_extract_features_shapes():
    audio = pad_to_multiple(tone(300, 0.33), HOP)
    f0, loudness, confidence = extract_features(audio, SAMPLE_RATE, HOP)
    assert f0.shape == loudness.shape == confidence.shape == (audio.size // HOP,)


def test_load_audio_resamples_and_mixes_to_mono(tmp_path):
    t = np.arange(44100) / 44100
    stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 440 * t)], axis=1) * 0.5
    sf.write(tmp_path / "in.wav", stereo, 44100)
    audio = load_audio(tmp_path / "in.wav", SAMPLE_RATE)
    assert audio.ndim == 1 and audio.dtype == np.float32
    assert audio.size == pytest.approx(SAMPLE_RATE, abs=2)
    f0, _ = estimate_f0(audio, SAMPLE_RATE, HOP)
    assert np.median(f0) == pytest.approx(440.0, rel=0.01)


def test_trim_silence_and_padding():
    audio = np.concatenate([np.zeros(8000), tone(440, 0.5), np.zeros(8000)]).astype(np.float32)
    trimmed = trim_silence(audio, SAMPLE_RATE)
    assert 8000 <= trimmed.size <= 8000 + 2 * 1600 + 1
    assert trim_silence(np.zeros(100, dtype=np.float32), SAMPLE_RATE).size == 0
    assert pad_to_multiple(np.ones(100), 64).size == 128
    assert pad_to_multiple(np.ones(128), 64).size == 128
