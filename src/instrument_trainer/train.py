"""Training loop and checkpoint handling."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from tqdm import trange

from instrument_trainer.dataset import WindowSampler, load_manifest
from instrument_trainer.model import InstrumentModel, ModelConfig, MultiScaleSpectralLoss

CHECKPOINT_NAME = "checkpoint.pt"
LOG_NAME = "log.jsonl"


@dataclass
class TrainConfig:
    steps: int = 10000
    batch_size: int = 16
    learning_rate: float = 1e-3
    window_seconds: float = 4.0
    checkpoint_every: int = 500
    log_every: int = 50
    seed: int = 0


def pick_device(name: str = "auto") -> torch.device:
    """``auto`` uses a CUDA GPU when present and the CPU otherwise.

    Apple-silicon GPUs work with ``--device mps`` but are opt-in.
    """
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def save_checkpoint(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)  # never leave a half-written checkpoint behind


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> dict:
    path = Path(path)
    if path.is_dir():
        path = path / CHECKPOINT_NAME
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint at {path}")
    return torch.load(path, map_location=device, weights_only=True)


def train(
    dataset_dir: str | Path,
    run_dir: str | Path,
    model_config: ModelConfig | None = None,
    train_config: TrainConfig | None = None,
    device: str = "auto",
    resume: bool = False,
    progress=lambda message: None,
) -> dict:
    """Train a model on a prepared dataset. Returns a summary of the run.

    With ``resume=True`` training continues from the checkpoint in ``run_dir``
    until ``train_config.steps`` total steps have been taken.
    """
    train_config = train_config or TrainConfig()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / CHECKPOINT_NAME
    torch_device = pick_device(device)

    checkpoint = None
    if resume and checkpoint_path.is_file():
        checkpoint = load_checkpoint(checkpoint_path, torch_device)
        model_config = ModelConfig(**checkpoint["model_config"])
    elif checkpoint_path.is_file():
        raise FileExistsError(
            f"{checkpoint_path} already exists. Use --resume to continue it or pick another folder."
        )

    torch.manual_seed(train_config.seed)
    manifest = load_manifest(dataset_dir)
    if model_config is None:
        model_config = ModelConfig(
            sample_rate=manifest["sample_rate"], hop_size=manifest["hop_size"]
        )
    if (model_config.sample_rate, model_config.hop_size) != (
        manifest["sample_rate"],
        manifest["hop_size"],
    ):
        raise ValueError(
            "The dataset was prepared at "
            f"{manifest['sample_rate']} Hz / hop {manifest['hop_size']}, but the model expects "
            f"{model_config.sample_rate} Hz / hop {model_config.hop_size}."
        )
    window_frames = max(
        int(train_config.window_seconds * model_config.sample_rate / model_config.hop_size), 1
    )
    sampler = WindowSampler(dataset_dir, window_frames, seed=train_config.seed)

    model = InstrumentModel(model_config).to(torch_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_config.learning_rate)
    step = 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        step = int(checkpoint["step"])
        sampler.rng = np.random.default_rng(train_config.seed + step)
        progress(f"resuming from step {step}")
    else:
        checkpoint = {"step": 0}

    def payload() -> dict:
        return {
            "format_version": 1,
            "model_config": model_config.to_dict(),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "step": step,
            "stats": {key: float(value) for key, value in manifest["stats"].items()},
            "train_config": asdict(train_config),
        }

    criterion = MultiScaleSpectralLoss()
    model.train()
    first_loss = last_loss = 0
    recent: list[float] = []
    started = time.time()
    pbar = trange(train_config.steps, desc="Training", unit="step")
    with open(run_dir / LOG_NAME, "a") as log:
        for step in pbar:
            audio, f0, loudness = (
                torch.from_numpy(array).to(torch_device)
                for array in sampler.batch(train_config.batch_size)
            )
            loss = criterion(model(f0, loudness), audio)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss became {loss.item()} at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            step += 1

            value = float(loss.item())
            recent.append(value)
            if first_loss == 0:
                first_loss = value
            if step % train_config.log_every == 0 or step == train_config.steps:
                last_loss = float(np.mean(recent))
                recent.clear()
                log.write(json.dumps({"step": step, "loss": round(last_loss, 5)}) + "\n")
                log.flush()
                # progress(f"step {step}/{train_config.steps}  loss {last_loss:.4f}")
            if step % train_config.checkpoint_every == 0:
                save_checkpoint(checkpoint_path, payload())
                checkpoint["step"] = step
                progress(f"\nCheckpoint saved at step {step}.")

            pbar.set_postfix(loss=last_loss, checkpoint=checkpoint["step"])
    save_checkpoint(checkpoint_path, payload())
    return {
        "checkpoint": str(checkpoint_path),
        "step": step,
        "first_loss": first_loss,
        "last_loss": last_loss if last_loss is not None else first_loss,
        "device": str(torch_device),
        "seconds": round(time.time() - started, 1),
    }
