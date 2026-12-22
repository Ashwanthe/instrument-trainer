"""Command-line interface: ``instrument-trainer <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from instrument_trainer import __version__


def _say(message: str) -> None:
    print(message, flush=True)


def _cmd_prepare(args: argparse.Namespace) -> int:
    from instrument_trainer.dataset import prepare_dataset

    manifest = prepare_dataset(
        args.recordings,
        args.output,
        sample_rate=args.sample_rate,
        normalize=args.normalize,
        progress=_say,
    )
    stats = manifest["stats"]
    _say(
        f"\nDataset ready in {args.output}: {len(manifest['recordings'])} recordings, "
        f"{stats['total_seconds'] / 60:.1f} min, pitch range "
        f"{stats['f0_low']:.0f}-{stats['f0_high']:.0f} Hz"
    )
    if manifest["skipped"]:
        _say(f"{len(manifest['skipped'])} file(s) skipped; see manifest.json for reasons.")
    for warning in manifest["warnings"]:
        _say(f"warning: {warning}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from instrument_trainer.model import ModelConfig
    from instrument_trainer.train import TrainConfig, train

    model_config = None
    if args.hidden_size is not None or args.harmonics is not None:
        from instrument_trainer.dataset import load_manifest

        manifest = load_manifest(args.dataset)
        defaults = ModelConfig()
        model_config = ModelConfig(
            sample_rate=manifest["sample_rate"],
            hop_size=manifest["hop_size"],
            hidden_size=args.hidden_size or defaults.hidden_size,
            n_harmonics=args.harmonics or defaults.n_harmonics,
        )
    summary = train(
        args.dataset,
        args.output,
        model_config=model_config,
        train_config=TrainConfig(
            steps=args.steps,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            window_seconds=args.window_seconds,
            checkpoint_every=args.checkpoint_every,
            log_every=args.log_every,
            seed=args.seed,
        ),
        device=args.device,
        resume=args.resume,
        progress=_say,
    )
    _say(
        f"\nFinished {summary['step']} steps on {summary['device']} in {summary['seconds']} s. "
        f"Model saved to {summary['checkpoint']}"
    )
    return 0


def _cmd_transfer(args: argparse.Namespace) -> int:
    from instrument_trainer.audio import load_audio, save_audio
    from instrument_trainer.infer import load_model, transfer

    model, stats, _ = load_model(args.checkpoint, args.device)
    audio = load_audio(args.input, model.config.sample_rate)
    pitch_shift = args.pitch_shift if args.pitch_shift == "auto" else float(args.pitch_shift)
    output, applied = transfer(
        model, stats, audio, pitch_shift=pitch_shift, match_loudness=not args.keep_loudness
    )
    save_audio(args.output, output, model.config.sample_rate)
    _say(
        f"Wrote {args.output} (pitch shifted {applied['pitch_shift_semitones']:+.0f} semitones, "
        f"loudness {applied['loudness_offset_db']:+.1f} dB)"
    )
    if applied["voiced_fraction"] < 0.4:
        _say("warning: little clear pitch was found in the input; expect a rough result.")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from instrument_trainer.audio import save_audio
    from instrument_trainer.infer import demo, load_model

    model, stats, _ = load_model(args.checkpoint, args.device)
    save_audio(args.output, demo(model, stats), model.config.sample_rate)
    _say(f"Wrote {args.output}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if path.is_dir() and (path / "manifest.json").is_file():
        from instrument_trainer.dataset import load_manifest

        manifest = load_manifest(path)
        info = {
            "kind": "dataset",
            "sample_rate": manifest["sample_rate"],
            "recordings": len(manifest["recordings"]),
            "skipped": len(manifest["skipped"]),
            **manifest["stats"],
            "warnings": manifest["warnings"],
        }
    else:
        from instrument_trainer.train import load_checkpoint

        data = load_checkpoint(path)
        info = {
            "kind": "model",
            "step": data["step"],
            **data["model_config"],
            "trained_on": data["stats"],
        }
    _say(json.dumps(info, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="instrument-trainer",
        description="Train a neural model of a musical instrument from your own recordings.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="analyse recordings into a training dataset")
    prepare.add_argument("recordings", help="folder of audio files (wav, flac, ogg, mp3, aiff)")
    prepare.add_argument("-o", "--output", required=True, help="dataset folder to create")
    prepare.add_argument("--sample-rate", type=int, default=16000)
    prepare.add_argument(
        "--normalize", action="store_true", help="bring every recording to the same peak level"
    )
    prepare.set_defaults(run=_cmd_prepare)

    train = commands.add_parser("train", help="train a model on a prepared dataset")
    train.add_argument("dataset", help="folder made by `prepare`")
    train.add_argument("-o", "--output", required=True, help="run folder for the model and log")
    train.add_argument("--steps", type=int, default=10000)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--window-seconds", type=float, default=4.0)
    train.add_argument("--checkpoint-every", type=int, default=500)
    train.add_argument("--log-every", type=int, default=50)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--hidden-size", type=int, default=None, help="network width (default 256)")
    train.add_argument("--harmonics", type=int, default=None, help="oscillators (default 64)")
    train.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    train.add_argument("--resume", action="store_true", help="continue the run in --output")
    train.set_defaults(run=_cmd_train)

    transfer = commands.add_parser(
        "transfer", help="re-play a recording with the trained instrument"
    )
    transfer.add_argument("checkpoint", help="run folder or checkpoint.pt")
    transfer.add_argument("input", help="monophonic audio to re-play (voice, whistle, any melody)")
    transfer.add_argument("-o", "--output", required=True, help="audio file to write")
    transfer.add_argument(
        "--pitch-shift", default="auto", help="semitones, or `auto` to shift by whole octaves"
    )
    transfer.add_argument(
        "--keep-loudness", action="store_true", help="do not match the instrument's loudness"
    )
    transfer.add_argument("--device", default="auto")
    transfer.set_defaults(run=_cmd_transfer)

    demo = commands.add_parser("demo", help="render a scale so you can hear the model")
    demo.add_argument("checkpoint", help="run folder or checkpoint.pt")
    demo.add_argument("-o", "--output", required=True, help="audio file to write")
    demo.add_argument("--device", default="auto")
    demo.set_defaults(run=_cmd_demo)

    info = commands.add_parser("info", help="describe a dataset folder or a trained model")
    info.add_argument("path")
    info.set_defaults(run=_cmd_info)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, ArithmeticError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
