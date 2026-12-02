"""5-limit just-intonation Tonnetz strip. Exact Fractions first, floats only at the edge."""
from __future__ import annotations

from fractions import Fraction

from . import config as C


def _cell_fraction(c: int) -> Fraction:
    f = C.ROOT
    for k in range(c):
        f *= C.STEP_RATIOS[k % 2]
    return f


CELL_FRAC = tuple(_cell_fraction(c) for c in range(C.N_CELLS))
CELL_HZ = tuple(float(f) for f in CELL_FRAC)

# pad: one octave below (exact power of two)
PAD_FRAC = tuple(f / 2 for f in CELL_FRAC)
PAD_HZ = tuple(float(f) for f in PAD_FRAC)


def _bass_fraction(f: Fraction) -> Fraction:
    while f >= 2 * C.BASS_LO:
        f /= 2
    while f < C.BASS_LO:
        f *= 2
    return f


BASS_FRAC = tuple(_bass_fraction(f) for f in CELL_FRAC)
BASS_HZ = tuple(float(f) for f in BASS_FRAC)


def table() -> list[dict]:
    rows = []
    for c in range(C.N_CELLS):
        rows.append({
            "cell": c, "name": C.CELL_NAMES[c],
            "ratio_to_D4": str(CELL_FRAC[c] / C.ROOT),
            "bars_hz": CELL_HZ[c], "pad_hz": PAD_HZ[c], "bass_hz": BASS_HZ[c],
        })
    return rows


assert CELL_FRAC[2] == 440, "A4 must be exactly 440 Hz"
