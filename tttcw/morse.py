"""Morse code table and text -> keying-element conversion."""

from __future__ import annotations

CODE: dict[str, str] = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
    "G": "--.", "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..",
    "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
    "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
    "Y": "-.--", "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..", "9": "----.",
    ".": ".-.-.-", ",": "--..--", "?": "..--..", "/": "-..-.", "=": "-...-",
    "+": ".-.-.", "-": "-....-",
}

# Model output alphabet. Index 0 is reserved for the CTC blank.
ALPHABET = " " + "".join(CODE)
BLANK = 0
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(ALPHABET)}
ID_TO_CHAR = {i: c for c, i in CHAR_TO_ID.items()}

# Element kinds: (is_key_down, length in dot units, kind)
# kind: "dit", "dah", "el" (intra-char gap), "ch" (inter-char gap), "wd" (word gap)


def normalize(text: str) -> str:
    """Upper-case, drop unsupported characters, collapse spaces."""
    out = "".join(c for c in text.upper() if c == " " or c in CODE)
    return " ".join(out.split())


def elements(text: str) -> list[tuple[bool, str]]:
    """Ideal element sequence for `text` (already normalized)."""
    seq: list[tuple[bool, str]] = []
    words = text.split(" ")
    for wi, word in enumerate(words):
        for ci, ch in enumerate(word):
            for ei, sym in enumerate(CODE[ch]):
                if ei:
                    seq.append((False, "el"))
                seq.append((True, "dit" if sym == "." else "dah"))
            if ci < len(word) - 1:
                seq.append((False, "ch"))
        if wi < len(words) - 1:
            seq.append((False, "wd"))
    return seq


def encode_label(text: str) -> list[int]:
    return [CHAR_TO_ID[c] for c in text]


def decode_label(ids) -> str:
    return "".join(ID_TO_CHAR.get(int(i), "") for i in ids)
