# Contributing

Thanks for helping. Code, documentation, bug reports and listening tests on real instruments
are all useful.

## Set up

```bash
git clone https://github.com/Ashwanthe/instrument-trainer.git
cd instrument-trainer
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Before opening a pull request

```bash
ruff check .
ruff format .
pytest
```

CI runs the same three commands on Linux, macOS and Windows, and builds the package. A pull
request needs all of them green.

## Where things live

| Path | What it does |
| --- | --- |
| `src/instrument_trainer/audio.py` | Reading, writing, resampling and trimming audio |
| `src/instrument_trainer/features.py` | Pitch (YIN) and loudness extraction |
| `src/instrument_trainer/dataset.py` | `prepare`: recordings to dataset; training-window sampling |
| `src/instrument_trainer/model.py` | The network, the harmonic and noise synthesisers, the loss |
| `src/instrument_trainer/train.py` | Training loop and checkpoints |
| `src/instrument_trainer/infer.py` | Timbre transfer and the demo scale |
| `src/instrument_trainer/cli.py` | The `instrument-trainer` command |
| `tests/` | Unit tests and an end-to-end test that runs the whole CLI on synthetic audio |

## Guidelines

- **Pick something from the [roadmap](ROADMAP.md)** or open an issue first for anything large,
  so the approach can be agreed before you write it.
- **Add a test** for behaviour you add or fix. Tests generate their own audio; do not commit
  recordings to the repository.
- **Keep the test suite fast.** It runs in a few seconds on a CPU; use tiny models and short
  clips.
- **Changes to sound quality** are hard to judge from a loss number. Describe what you listened
  to and, where you can, attach before and after audio to the pull request.
- **Checkpoint and dataset formats** carry a `format_version`. If you change what is stored,
  keep old files loading or bump the version and say so in the pull request.

## Recordings and licensing

Only share recordings you made yourself or have clear permission to share, and say which
licence they are under. Do not post recordings of other people's performances or commercial
releases in issues or pull requests.

## Reporting bugs

Use the bug report template. The output of `instrument-trainer info` on your dataset or run
folder, your operating system and your PyTorch version make problems much quicker to find.

## Conduct

Be kind and assume good faith. See the [code of conduct](CODE_OF_CONDUCT.md).
