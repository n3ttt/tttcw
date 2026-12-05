"""Write a synthetic dataset: one WAV per sample plus a JSONL manifest.

    python -m tttcw.dataset out/ --n 10000 --seed 1
"""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from .synth import SR, render
from .textgen import random_text


def write_wav(path: Path, audio: np.ndarray) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def generate(out: Path, n: int, seed: int) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"
    with manifest.open("w") as f:
        for i in range(n):
            rng = np.random.default_rng([seed, i])   # each sample reproducible alone
            s = render(random_text(rng), rng)
            name = f"{i:07d}.wav"
            write_wav(out / name, s.audio)
            f.write(json.dumps({"file": name, "text": s.text,
                                "seconds": len(s.audio) / SR, **s.meta},
                               default=float) + "\n")
    return manifest


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    print(generate(a.out, a.n, a.seed))


if __name__ == "__main__":
    main()
