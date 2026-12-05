"""Synthetic CW audio: a human-ish fist, a transmitter, and an HF channel.

Everything is driven by a numpy Generator so a (seed -> sample) mapping is
reproducible. SNR is quoted in a 2500 Hz reference bandwidth, the convention
used by RBN/CW Skimmer and WSJT-X, so numbers compare with on-air reports.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

from .morse import elements, normalize
from .textgen import random_text

SR = 8000  # sample rate used throughout the project


@dataclass
class Fist:
    """How the operator sends. Lengths are in dot units of the base speed."""

    wpm: float = 25.0
    style: str = "keyer"          # keyer | bug | straight
    dah_ratio: float = 3.0        # dah length / dit length
    weight: float = 0.0           # extra key-down per element, in dots (+ heavy, - light)
    jitter: float = 0.0           # relative s.d. of each element length
    char_gap: float = 3.0         # dots between characters
    word_gap: float = 7.0         # dots between words
    drift: float = 0.0            # s.d. of slow speed wander (relative)

    @staticmethod
    def random(rng: np.random.Generator, wpm_range=(5, 50)) -> "Fist":
        style = rng.choice(["keyer", "keyer", "bug", "straight"])
        wpm = float(rng.uniform(*wpm_range))
        if style == "keyer":
            return Fist(wpm, style, 3.0, rng.uniform(-0.15, 0.25), rng.uniform(0, 0.04),
                        rng.uniform(2.8, 4.5), rng.uniform(6.0, 10.0), rng.uniform(0, 0.02))
        if style == "bug":
            return Fist(wpm, style, rng.uniform(3.0, 4.5), rng.uniform(-0.1, 0.3),
                        rng.uniform(0.05, 0.15), rng.uniform(2.5, 5.0),
                        rng.uniform(5.0, 12.0), rng.uniform(0.01, 0.05))
        return Fist(wpm, style, rng.uniform(2.4, 4.2), rng.uniform(-0.2, 0.4),
                    rng.uniform(0.08, 0.25), rng.uniform(2.2, 6.0),
                    rng.uniform(5.0, 14.0), rng.uniform(0.02, 0.08))


def keying(text: str, fist: Fist, rng: np.random.Generator) -> list[tuple[bool, float]]:
    """(key_down, seconds) segments for `text` sent with `fist`."""
    dot = 1.2 / fist.wpm
    base = {"dit": 1.0, "dah": fist.dah_ratio, "el": 1.0,
            "ch": fist.char_gap, "wd": fist.word_gap}
    out: list[tuple[bool, float]] = []
    speed = 1.0
    for down, kind in elements(text):
        speed = float(np.clip(speed * np.exp(rng.normal(0, fist.drift)), 0.6, 1.6))
        n = base[kind]
        # A bug makes dits mechanically: only the dahs and gaps are human.
        jit = 0.01 if (fist.style == "bug" and kind == "dit") else fist.jitter
        n *= max(0.3, 1.0 + rng.normal(0, jit))
        if kind in ("dit", "dah"):
            n += fist.weight
        elif kind == "el":
            n -= fist.weight
        out.append((down, max(0.2, n) * dot / speed))
    return out


@dataclass
class Tx:
    freq: float = 600.0     # audio pitch, Hz
    rise: float = 0.005     # raised-cosine edge, s (small = clicks)
    chirp: float = 0.0      # Hz shift at key-down, decays with tau 20 ms
    hum: float = 0.0        # relative AM hum at 100/120 Hz

    @staticmethod
    def random(rng: np.random.Generator, f_range=(300, 1000)) -> "Tx":
        return Tx(float(rng.uniform(*f_range)), float(rng.uniform(0.001, 0.008)),
                  float(rng.choice([0.0, 0.0, 0.0, rng.uniform(5, 60)])),
                  float(rng.choice([0.0, 0.0, 0.0, rng.uniform(0.05, 0.3)])))


def envelope(segs, n: int, rise: float, lead: int) -> np.ndarray:
    """Shaped key envelope (0..1) plus the hard key-down truth mask."""
    hard = np.zeros(n, dtype=np.float32)
    t = lead
    for down, dur in segs:
        k = int(round(dur * SR))
        if down:
            hard[t:t + k] = 1.0
        t += k
    r = max(1, int(rise * SR))
    kern = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, r))
    kern = np.diff(np.concatenate([[0.0], kern]))   # derivative of the edge
    env = np.convolve(hard, kern)[:n]               # = hard edges smoothed
    return np.clip(env, 0, 1).astype(np.float32), hard


def tone(env: np.ndarray, hard: np.ndarray, tx: Tx, rng) -> np.ndarray:
    n = len(env)
    f = np.full(n, tx.freq)
    if tx.chirp:
        onsets = np.flatnonzero(np.diff(np.concatenate([[0], hard])) > 0)
        since = np.full(n, 1e9)
        for o in onsets:
            since[o:] = np.arange(n - o) / SR
        f = f + tx.chirp * np.exp(-since / 0.02)
    phase = 2 * np.pi * np.cumsum(f) / SR + rng.uniform(0, 2 * np.pi)
    sig = env * np.sin(phase)
    if tx.hum:
        t = np.arange(n) / SR
        sig *= 1 + tx.hum * np.sin(2 * np.pi * rng.choice([100, 120]) * t)
    return sig


def qsb(n: int, rng, rate=(0.05, 2.0), depth_db=(0, 30)) -> np.ndarray:
    """Slow Rayleigh-like fading gain, normalized to mean power 1."""
    hz = rng.uniform(*rate)
    depth = rng.uniform(*depth_db)
    if depth < 1:
        return np.ones(n)
    m = int(n / SR * hz * 4) + 4                    # control points
    pts = rng.normal(size=(m, 2))
    xs = np.linspace(0, n, m)
    i = np.interp(np.arange(n), xs, pts[:, 0])
    q = np.interp(np.arange(n), xs, pts[:, 1])
    g = np.hypot(i, q)
    g_db = 20 * np.log10(g / np.sqrt(np.mean(g**2)) + 1e-6)
    g_db = np.clip(g_db, -depth, 6)
    g = 10 ** (g_db / 20)
    return g / np.sqrt(np.mean(g**2))


def noise(n: int, snr_db: float, sig_power: float, rng, qrn=0.0) -> np.ndarray:
    """AWGN scaled so SNR is measured in 2500 Hz (full band is SR/2)."""
    p_2500 = sig_power / 10 ** (snr_db / 10)
    p_full = p_2500 * (SR / 2) / 2500
    w = rng.normal(0, np.sqrt(p_full), n)
    if qrn:
        hits = rng.random(n) < qrn / SR             # qrn = crashes per second
        w += np.convolve(hits * rng.normal(0, 30 * np.sqrt(p_full), n),
                         np.exp(-np.arange(80) / 15), "same")
    return w


@dataclass
class Sample:
    audio: np.ndarray           # float32, SR Hz
    text: str                   # label for the wanted signal
    key: np.ndarray             # hard key-down truth for the wanted signal
    meta: dict = field(default_factory=dict)


def render(text: str, rng: np.random.Generator, *, fist: Fist | None = None,
           tx: Tx | None = None, snr_db: float | None = None,
           qsb_on: bool | None = None, qrm: int | None = None,
           qrn: float | None = None, pad=(0.1, 0.8)) -> Sample:
    """Render one training example. Unset options are randomized."""
    text = normalize(text)
    fist = fist or Fist.random(rng)
    tx = tx or Tx.random(rng)
    snr_db = float(rng.uniform(-15, 25)) if snr_db is None else snr_db
    qsb_on = bool(rng.random() < 0.5) if qsb_on is None else qsb_on
    qrm = int(rng.choice([0, 0, 0, 1, 2])) if qrm is None else qrm
    qrn = float(rng.choice([0, 0, rng.uniform(0.5, 8)])) if qrn is None else qrn

    segs = keying(text, fist, rng)
    lead = int(rng.uniform(*pad) * SR)
    n = lead + int(sum(d for _, d in segs) * SR) + int(rng.uniform(*pad) * SR)
    env, hard = envelope(segs, n, tx.rise, lead)
    sig = tone(env, hard, tx, rng)
    if qsb_on:
        sig *= qsb(n, rng)
    p_sig = 0.5  # key-down power of a unit sine; SNR refers to key-down

    audio = sig.copy()
    qrm_meta = []
    for _ in range(qrm):
        other = Tx.random(rng)
        if abs(other.freq - tx.freq) < 60:          # keep it interference, not a twin
            other.freq = tx.freq + rng.choice([-1, 1]) * rng.uniform(60, 400)
        other.freq = float(np.clip(other.freq, 150, 3500))
        osegs = keying(normalize(random_text(rng)), Fist.random(rng), rng)
        oenv, ohard = envelope(osegs, n, other.rise, int(rng.integers(0, max(1, n // 2))))
        rel = 10 ** (rng.uniform(-10, 10) / 20)
        audio += rel * tone(oenv, ohard, other, rng)
        qrm_meta.append({"freq": other.freq, "rel_db": 20 * np.log10(rel)})

    audio += noise(n, snr_db, p_sig, rng, qrn)
    audio = (audio / (np.max(np.abs(audio)) + 1e-9) * 0.9).astype(np.float32)
    meta = {"fist": asdict(fist), "tx": asdict(tx), "snr_db": snr_db,
            "qsb": qsb_on, "qrm": qrm_meta, "qrn": qrn, "lead_s": lead / SR}
    return Sample(audio, text, hard, meta)
