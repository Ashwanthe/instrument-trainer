# Roadmap

The goal: anyone with an instrument and a microphone can train a model of it, without needing
to understand machine learning.

Work is grouped into milestones. Items marked **good first issue** are self-contained and need
no machine-learning background. If you want to take one, open an issue (or comment on the
existing one) so work is not duplicated.

## Done: 0.1 — working pipeline

- [x] `prepare`: load any common audio format, trim silence, extract pitch (YIN) and loudness
- [x] `train`: DDSP-style harmonic-plus-noise model, checkpoints, resume, loss log
- [x] `transfer`: re-play a melody with the trained instrument, automatic octave and loudness
      matching
- [x] `demo` and `info` commands
- [x] Test suite, lint, CI on Linux, macOS and Windows, release workflow

## 0.2 — sound quality

- [ ] Learnable reverb, so room sound is separated from the instrument's timbre
- [ ] Optional neural pitch tracker (CREPE or PESTO) behind `prepare --pitch-tracker`
- [ ] 44.1/48 kHz models (today everything is 16 kHz)
- [ ] Learning-rate schedule and a validation split, with a held-out loss in the log
- [ ] Render a short audio preview at each checkpoint so progress can be heard
      (**good first issue**)
- [ ] Listening benchmark: a small set of freely licensed recordings (flute, violin, trumpet,
      voice) with reference results, so quality changes can be compared between versions

## 0.3 — easier to use

- [ ] `instrument-trainer check recordings/`: a pre-flight report on clipping, noise floor,
      polyphony and total length before any training (**good first issue**)
- [ ] Progress bar with time remaining during training (**good first issue**)
- [ ] `export` a trained model to a single portable file (TorchScript or ONNX)
- [ ] Automatic choice of `mps` on Apple silicon once it is verified across PyTorch versions
- [ ] Play a model from a MIDI file (`render song.mid`)
- [ ] Publish to PyPI so installation is `pip install instrument-trainer`
- [ ] Documentation site with a recording guide and audio examples

## 0.4 — upload in the browser

- [ ] Local web app: drag in recordings, watch training, audition and download the model
- [ ] Record directly from the microphone in the browser
- [ ] One-click notebook (Colab or similar) for people without a suitable computer

## Later

- [ ] Real-time playing: a plugin or standalone app driven by MIDI or live audio
- [ ] Polyphonic and percussive instruments (needs a different model family)
- [ ] A shared model zoo, with clear licensing and consent rules for contributed recordings
- [ ] Fine-tuning from a pretrained model so even less audio is needed

## Known issues

- YIN pitch tracking loses precision above roughly 1.5 kHz at a 16 kHz sample rate.
- Recordings shorter than one training window are padded with silence, which slightly
  over-represents silence for datasets made of very short clips.
- `transfer` shifts by whole octaves only; a melody that spans more than the instrument's
  trained range will have notes outside what the model has heard.
