"""Random on-air-looking text: callsigns, contest exchanges, ragchew, junk."""

from __future__ import annotations

import numpy as np

PREFIXES = ("K W N AA AB AC AD AE AF AG AI AJ AK KA KB KC KD KE KF KG KI KJ KK "
            "WA WB WD WQ VE VA G M 2E EI F DL DJ DK DO I IK IZ EA EA8 CT PA ON OZ SM "
            "LA OH SP OK OM HA YO LZ UA RA RU UR UT YL LY ES S5 9A E7 SV 4X JA JH JR "
            "BG BH HL VK ZL ZS PY LU CE CX HK XE KH6 KL7 KP4 VP2 P4 8P J3 ZF V3 9Y "
            "5B 4L EX UN A6 A7 9K HZ VU YB 9M DU").split()
STATES = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS "
          "MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV "
          "WI WY ON QC BC AB").split()
NAMES = "BOB JIM TOM AJ MIKE DAVE JOHN BILL ED AL STEVE PAUL RON JOE KEN DAN ANN SUE".split()
WORDS = ("CQ DE TEST UR RST NAME QTH ES TNX FB OM GM GA GE 73 88 TU PSE AGN RIG "
         "ANT WX HR QRZ QSL QRP QRO BK K KN SK AR BT RPT HW CPY SRI WID FER THE "
         "AND IS IN AT ON MY YOUR VERY GOOD SIGNAL WATTS DIPOLE YAGI SUNNY RAIN "
         "COLD WARM CLOUDY NICE TO MEET YOU AGAIN SOON CUL BEST REGARDS").split()
CUT = str.maketrans({"0": "T", "9": "N"})


def callsign(rng: np.random.Generator) -> str:
    p = rng.choice(PREFIXES)
    if not p[-1].isdigit():
        p += str(rng.integers(0, 10))
    suf = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), rng.integers(1, 4)))
    c = p + suf
    r = rng.random()
    if r < 0.05:
        c += "/P"
    elif r < 0.08:
        c += "/" + str(rng.integers(0, 10))
    elif r < 0.10:
        c = rng.choice(["VP2E", "KH6", "F", "EA8"]) + "/" + c
    return c


def exchange(rng) -> str:
    kind = rng.integers(0, 5)
    rst = "5NN" if rng.random() < 0.8 else "599"
    if kind == 0:   # CQ WW: zone
        z = str(rng.integers(1, 41))
        return f"{rst} {z.translate(CUT) if rng.random() < 0.3 else z}"
    if kind == 1:   # serial
        n = str(rng.integers(1, 2500))
        return f"{rst} {n.translate(CUT) if rng.random() < 0.3 else n}"
    if kind == 2:   # ARRL DX: state / power
        return f"{rst} " + (rng.choice(STATES) if rng.random() < 0.5
                            else rng.choice(["100", "KW", "1K", "500", "TT", "5"]))
    if kind == 3:   # Sweepstakes-ish
        return (f"{rng.integers(1, 1500)} {rng.choice(list('QABUMS'))} "
                f"{callsign(rng)} {rng.integers(0, 100):02d} {rng.choice(STATES)}")
    return f"{rst} {rng.choice(NAMES)} {rng.choice(STATES)}"


def random_text(rng: np.random.Generator, max_chars: int = 48) -> str:
    """One utterance; length capped so samples stay a few seconds long."""
    r = rng.random()
    a, b = callsign(rng), callsign(rng)
    if r < 0.2:
        t = f"CQ {rng.choice(['', 'TEST ', 'DX '])}{a} {a}{rng.choice([' K', ''])}"
    elif r < 0.4:
        t = f"{a} {exchange(rng)}"
    elif r < 0.55:
        t = f"TU {a} {rng.choice(['', 'TEST', 'UP'])}"
    elif r < 0.75:
        n = rng.integers(2, 8)
        t = " ".join(rng.choice(WORDS, n))
        if rng.random() < 0.5:
            t = f"{a} DE {b} " + t
    elif r < 0.9:
        t = " ".join(callsign(rng) for _ in range(rng.integers(1, 4)))
    else:   # uniform random characters so the model can't lean on a language model
        alpha = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/?.,=")
        t = " ".join("".join(rng.choice(alpha, rng.integers(1, 6)))
                     for _ in range(rng.integers(1, 6)))
    t = " ".join(t.split())
    return t[:max_chars].rsplit(" ", 1)[0] if len(t) > max_chars else t
