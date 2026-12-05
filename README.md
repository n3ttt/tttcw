# tttcw

Open-source, AI-backed Morse (CW) decoder. Goal: beat fldigi, CW Skimmer and MRP40
on accuracy, measured by character error rate (CER) on a shared benchmark, with no
speed or threshold knobs to set. GPL-3.0. Companion to [tttlog](https://github.com/n3ttt/tttlog).

## Signal chain

```
Audio in (soundcard / rig, SDR IQ, WAV, tttlog rig audio)
  │
  ▼
DSP front end: 8 kHz → STFT → find CW peaks (many signals at once)
  │   per signal: narrow filter → envelope → AGC (rides QSB)
  ▼
Neural model: CNN + BiLSTM/Transformer → CTC → characters
  │   learns timing from examples, so hand-sent / bug fists are handled
  ▼
Language layer: beam search + callsign / contest / QSO vocabulary
  │
  ▼
Output: per-signal decode, confidence colour, click call → tttlog
```

## Status

- [x] Synthetic training-data generator (`tttcw.synth`, `tttcw.dataset`)
- [ ] Baseline model + CER benchmark (vs fldigi on the same files)
- [ ] Real-time streaming decode
- [ ] Multi-signal skimmer + UI, tttlog pane

## Training data

```bash
pip install -e ".[dev]"
tttcw-dataset data/train --n 100000 --seed 1
```

Each sample is randomized over:

| Axis | Range |
|---|---|
| Speed | 5–50 WPM, slow drift |
| Fist | keyer / bug (machine dits, human dahs) / straight key; dah ratio 2.4–4.5, weight, element jitter up to 25 %, char/word gap spread |
| Transmitter | pitch 300–1000 Hz, edge 1–8 ms (key clicks), chirp, hum |
| Channel | SNR −15…+25 dB in 2500 Hz (RBN/Skimmer convention), QSB 0–30 dB at 0.05–2 Hz, QRN crashes, 0–2 QRM signals ±60–400 Hz |
| Text | CQs, contest exchanges (cut numbers), ragchew words, callsign strings, uniform random characters |

Every sample comes with its label text, the hard key-down truth (for timing
diagnostics), and all the parameters used, in `manifest.jsonl`.
Samples are reproducible from `(seed, index)`.
