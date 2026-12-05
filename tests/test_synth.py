import numpy as np
import pytest

from tttcw.morse import ALPHABET, decode_label, elements, encode_label, normalize
from tttcw.synth import SR, Fist, Tx, keying, render
from tttcw.textgen import random_text


def test_paris_is_50_units():
    # PARIS + word gap = 50 dot units: the definition of WPM.
    segs = keying("PARIS", Fist(wpm=20), np.random.default_rng(0))
    total = sum(d for _, d in segs) + 7 * 1.2 / 20
    assert total == pytest.approx(50 * 1.2 / 20)


def test_label_roundtrip():
    t = normalize("cq test n3ttt 5nn 05 k!")
    assert t == "CQ TEST N3TTT 5NN 05 K"
    assert decode_label(encode_label(t)) == t
    ids = encode_label(t)
    assert 0 not in ids and max(ids) <= len(ALPHABET)


def test_elements_structure():
    e = elements("AE")
    assert e == [(True, "dit"), (False, "el"), (True, "dah"), (False, "ch"), (True, "dit")]


def test_clean_render_key_matches_audio():
    rng = np.random.default_rng(1)
    s = render("TEST", rng, fist=Fist(wpm=20), tx=Tx(freq=700), snr_db=60,
               qsb_on=False, qrm=0, qrn=0)
    assert s.text == "TEST"
    assert len(s.audio) == len(s.key)
    on = np.abs(s.audio[s.key > 0]).mean()
    off = np.abs(s.audio[s.key == 0]).mean()
    assert on > 20 * off
    # key-down time equals the ideal dot count: T(3) E(1) S(3) T(3) = 10 dots
    assert s.key.sum() / SR == pytest.approx(10 * 1.2 / 20, rel=0.02)


def test_snr_calibration():
    rng = np.random.default_rng(2)
    s = render("EEEE", rng, fist=Fist(wpm=20), tx=Tx(freq=700), snr_db=0,
               qsb_on=False, qrm=0, qrn=0)
    # Unnormalize: compare key-down tone power with noise power in 2500 Hz.
    a = s.audio.astype(float)
    p_n_full = np.var(a[: int(s.meta["lead_s"] * SR) - 10])
    p_sig = np.var(a[s.key > 0]) - p_n_full
    snr = 10 * np.log10(p_sig / (p_n_full * 2500 / (SR / 2)))
    assert snr == pytest.approx(0, abs=1.5)


@pytest.mark.parametrize("seed", range(30))
def test_random_render_is_sane(seed):
    rng = np.random.default_rng(seed)
    s = render(random_text(rng), rng)
    assert s.text and s.text == normalize(s.text)
    assert np.isfinite(s.audio).all() and np.abs(s.audio).max() <= 1
    assert 0.2 < len(s.audio) / SR < 60


def test_reproducible():
    a = render("CQ", np.random.default_rng(5)).audio
    b = render("CQ", np.random.default_rng(5)).audio
    assert np.array_equal(a, b)


def test_bug_dits_are_mechanical():
    rng = np.random.default_rng(3)
    f = Fist(wpm=20, style="bug", dah_ratio=3.8, jitter=0.15)
    segs = keying("SSSS HHHH", f, rng)
    dits = np.array([d for (down, d), (_, k) in zip(segs, elements("SSSS HHHH")) if k == "dit"])
    assert dits.std() / dits.mean() < 0.03


def test_dataset_writes_manifest(tmp_path):
    import json, wave
    from tttcw.dataset import generate
    m = generate(tmp_path, 3, seed=7)
    rows = [json.loads(l) for l in m.read_text().splitlines()]
    assert len(rows) == 3
    with wave.open(str(tmp_path / rows[0]["file"])) as w:
        assert w.getframerate() == SR
