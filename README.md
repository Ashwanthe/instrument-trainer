# instrument-trainer

Train a neural model of a musical instrument from your own recordings.

Record a few minutes of an instrument, point `instrument-trainer` at the folder, and it learns
that instrument's timbre. You can then play any melody through the model: hum, whistle or sing a
line and hear it come back as the instrument.

It is open source (MIT), runs on an ordinary laptop, and never sends your recordings anywhere.

> **Status: alpha.** The full pipeline works and is tested, but sound quality and the range of
> instruments it handles well are still being improved. See the [roadmap](ROADMAP.md).

## How it works

The model follows the [DDSP](https://arxiv.org/abs/2001.04643) approach. Instead of generating
audio sample by sample, a small network controls a synthesiser:

1. **Analyse.** Each recording is reduced to two curves: pitch and loudness.
2. **Learn.** The network learns, for a given pitch and loudness, how strong each harmonic of
   the note should be and how much breath or bow noise to add.
3. **Play.** Give the model the pitch and loudness of a new performance and the synthesiser
   renders it in the trained instrument's voice.

Because the synthesiser already knows how to produce pitched sound, the network only has to
learn timbre. That is why minutes of audio are enough, rather than hours.

## Install

Python 3.10 or newer is required.

```bash
git clone https://github.com/Ashwanthe/instrument-trainer.git
cd instrument-trainer
pip install -e .
```

## Quick start

Put your recordings in a folder (wav, flac, ogg, mp3 or aiff; any sample rate, mono or stereo).

```bash
# 1. Analyse the recordings into a dataset
instrument-trainer prepare my-recordings/ -o dataset/

# 2. Train (checkpoints are saved as it goes; stop and --resume any time)
instrument-trainer train dataset/ -o run/

# 3. Hear the model play a scale
instrument-trainer demo run/ -o scale.wav

# 4. Play your own melody through it
instrument-trainer transfer run/ humming.wav -o humming-as-instrument.wav
```

`instrument-trainer info dataset/` or `instrument-trainer info run/` describes a dataset or a
trained model, and every command accepts `--help`.

## Recording guide

The quality of the model depends mostly on the recordings.

| Do | Avoid |
| --- | --- |
| One note at a time (monophonic playing) | Chords, or several instruments together |
| 10 minutes or more in total; 2 minutes is the practical minimum | Backing tracks, metronomes, talking |
| The whole range of the instrument, quiet and loud | Heavy reverb, echo or effects |
| A dry room and a steady microphone position | Clipping and loud background noise |

`prepare` reports the total length and how much of the audio has a clear pitch, and warns when
either is low. Unreadable or silent files are skipped and listed in `dataset/manifest.json`.

Only upload recordings you made or have the right to use. A trained model reproduces the sound
of what it was trained on.

## Training notes

- The default is 10,000 steps. On a CPU this takes a while; a CUDA GPU is used automatically
  when present. On Apple silicon you can try `--device mps`.
- `--steps`, `--batch-size`, `--hidden-size` and `--harmonics` trade quality for speed.
- Loss values are appended to `run/log.jsonl`.
- `transfer` moves the input melody by whole octaves into the instrument's range and matches
  its loudness. Use `--pitch-shift 0` and `--keep-loudness` to turn that off.

## Use from Python

```python
from instrument_trainer.audio import load_audio, save_audio
from instrument_trainer.dataset import prepare_dataset
from instrument_trainer.infer import load_model, transfer
from instrument_trainer.train import TrainConfig, train

prepare_dataset("my-recordings", "dataset")
train("dataset", "run", train_config=TrainConfig(steps=5000))

model, stats, _ = load_model("run")
melody = load_audio("humming.wav", model.config.sample_rate)
audio, applied = transfer(model, stats, melody)
save_audio("out.wav", audio, model.config.sample_rate)
```

## Limits today

- Pitched, monophonic instruments only (flute, violin, trumpet, voice, sax and similar). Drums,
  piano chords and polyphonic material are out of scope for this model.
- Audio is modelled at 16 kHz, so output has no content above 8 kHz.
- Pitch tracking uses YIN, which is less precise on very high notes than a neural tracker.
- No reverb model yet: room sound in the recordings is partly learned as timbre.

Each of these has an entry in the [roadmap](ROADMAP.md).

## Contributing

Contributions are welcome, including recordings-related testing, documentation and code. Start
with [CONTRIBUTING.md](CONTRIBUTING.md) and the [roadmap](ROADMAP.md).

## Licence

[MIT](LICENSE).
