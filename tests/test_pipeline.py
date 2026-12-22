"""End-to-end: recordings -> dataset -> model -> audio, through the CLI."""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from conftest import SAMPLE_RATE, tone
from instrument_trainer.cli import main
from instrument_trainer.dataset import DatasetError, WindowSampler, prepare_dataset
from instrument_trainer.train import load_checkpoint

TINY = ["--hidden-size", "32", "--harmonics", "16", "--batch-size", "2", "--window-seconds", "1"]


def test_prepare_writes_a_usable_dataset(recordings, tmp_path):
    (recordings / "broken.wav").write_bytes(b"this is not audio")
    sf.write(recordings / "silent.wav", np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)

    manifest = prepare_dataset(recordings, tmp_path / "dataset")

    assert len(manifest["recordings"]) == 3
    assert {item["source"].split("/")[-1] for item in manifest["skipped"]} == {
        "broken.wav",
        "silent.wav",
    }
    stats = manifest["stats"]
    assert stats["total_seconds"] == pytest.approx(4.5, abs=0.3)
    assert 215 < stats["f0_low"] < stats["f0_median"] < stats["f0_high"] < 445
    assert stats["voiced_fraction"] > 0.8
    assert any("more convincing" in warning for warning in manifest["warnings"])
    assert json.loads((tmp_path / "dataset" / "manifest.json").read_text()) == manifest


def test_prepare_rejects_an_empty_folder(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(DatasetError):
        prepare_dataset(tmp_path / "empty", tmp_path / "dataset")


def test_sampler_pads_short_recordings(tmp_path):
    folder = tmp_path / "short"
    folder.mkdir()
    sf.write(folder / "note.wav", tone(440, 0.4), SAMPLE_RATE)
    prepare_dataset(folder, tmp_path / "dataset")
    audio, f0, loudness = WindowSampler(tmp_path / "dataset", window_frames=250).batch(3)
    assert audio.shape == (3, 250 * 64)
    assert f0.shape == loudness.shape == (3, 250)
    assert f0.min() > 0


def test_cli_prepare_train_resume_transfer_demo(recordings, tmp_path, capsys):
    dataset, run = str(tmp_path / "dataset"), str(tmp_path / "run")
    assert main(["prepare", str(recordings), "-o", dataset]) == 0
    assert main(["train", dataset, "-o", run, "--steps", "3", "--log-every", "1", *TINY]) == 0

    checkpoint = load_checkpoint(run)
    assert checkpoint["step"] == 3
    assert checkpoint["model_config"]["hidden_size"] == 32
    log = [json.loads(line) for line in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    assert [entry["step"] for entry in log] == [1, 2, 3]
    assert all(np.isfinite(entry["loss"]) for entry in log)

    # Training into an existing run needs --resume, which then continues the step count.
    assert main(["train", dataset, "-o", run, "--steps", "5", *TINY]) == 1
    assert "already exists" in capsys.readouterr().err
    assert main(["train", dataset, "-o", run, "--steps", "5", "--resume", *TINY]) == 0
    assert load_checkpoint(run)["step"] == 5

    melody = tmp_path / "melody.wav"
    sf.write(melody, np.concatenate([tone(147, 0.4, harmonics=2), tone(165, 0.4)]), SAMPLE_RATE)
    out = tmp_path / "out" / "transfer.wav"
    assert main(["transfer", run, str(melody), "-o", str(out)]) == 0
    audio, rate = sf.read(out)
    assert rate == SAMPLE_RATE and audio.size == int(0.8 * SAMPLE_RATE)
    assert np.isfinite(audio).all()
    # The melody sits around 150 Hz, the training data around 300 Hz: one octave up.
    assert "+12 semitones" in capsys.readouterr().out

    scale = tmp_path / "scale.wav"
    assert main(["demo", run, "-o", str(scale)]) == 0
    assert sf.info(scale).duration == pytest.approx(8 * 0.6, abs=0.05)

    assert main(["info", run]) == 0
    assert main(["info", dataset]) == 0
    printed = capsys.readouterr().out
    assert '"kind": "model"' in printed and '"kind": "dataset"' in printed


def test_cli_reports_missing_inputs(tmp_path, capsys):
    assert main(["train", str(tmp_path), "-o", str(tmp_path / "run")]) == 1
    assert "prepare" in capsys.readouterr().err
    assert main(["info", str(tmp_path / "nope.pt")]) == 1
