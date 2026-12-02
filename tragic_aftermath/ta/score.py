"""Stage 4: the score is built by exact symbolic operations on the automaton's space-time grid,
then rejected if it leaves any fragment. No audio exists yet."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from fractions import Fraction

import numpy as np

from . import config as C
from . import tuning as TU


@dataclass(frozen=True)
class Note:
    voice: str          # "bars" | "pad" | "bass"
    cell: int           # source cell of the automaton
    freq: Fraction      # exact frequency (Hz)
    on_gen: int
    off_gen: int        # exclusive
    vel: float          # 0..1, from the automaton's intensity at the onset generation

    @property
    def on(self) -> int:
        return C.gen_sample(self.on_gen)

    @property
    def final(self) -> bool:
        """Still sounding at the last generation: rings out instead of being damped."""
        return self.off_gen == C.N_GENS

    @property
    def off(self) -> int:
        return C.gen_sample(self.off_gen) + (C.FINAL_RING if self.final else 0)

    @property
    def hz(self) -> float:
        return float(self.freq)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["freq"] = str(self.freq)
        d.update(hz=self.hz, on=self.on, off=self.off)
        return d


# ------------------------------------------------------------------ exact grid operations
def shift(G: np.ndarray, k: int, G_hist: np.ndarray) -> np.ndarray:
    """Time shift by k generations: shift(G,k)[t] = G[t-k], using the primed past for t < k."""
    full = np.vstack([G_hist, G])
    h = len(G_hist)
    return full[h - k:h - k + len(G)]


def runs(col: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs of 1s in a 0/1 column, as [start, end) generation pairs."""
    out, start = [], None
    for t, v in enumerate(list(col) + [0]):
        if v and start is None:
            start = t
        elif not v and start is not None:
            out.append((start, t))
            start = None
    return out


def lowest(live: set[int]) -> set[int]:
    """L minus U(L), where U(L) = every cell above some live cell. Leaves the lowest live cell."""
    upper = {c for c in range(C.N_CELLS) for d in live if c > d}
    return live - upper


def velocity(I: float) -> float:
    return C.VEL_FLOOR + (1.0 - C.VEL_FLOOR) * float(I)


# ------------------------------------------------------------------ the three readouts
def bars_notes(G: np.ndarray, I: np.ndarray) -> list[Note]:
    notes = []
    for c in range(C.N_CELLS):
        for a, b in runs(G[:, c]):
            notes.append(Note("bars", c, TU.CELL_FRAC[c], a, b, velocity(I[a])))
    return notes


def pad_grid(G: np.ndarray, G_hist: np.ndarray) -> np.ndarray:
    P = G.copy()
    for k in C.PAD_MEMORY:
        P &= shift(G, k, G_hist)           # boolean AND with the grid one / two bars ago
    return P


def pad_notes(G: np.ndarray, G_hist: np.ndarray, I: np.ndarray) -> list[Note]:
    P = pad_grid(G, G_hist)
    notes = []
    for c in range(C.N_CELLS):
        for a, b in runs(P[:, c]):
            notes.append(Note("pad", c, TU.PAD_FRAC[c], a, b, float(I[a])))
    return notes


def bass_notes(G: np.ndarray, I: np.ndarray) -> list[Note]:
    beat_mask = (np.arange(len(G)) % C.BEAT_GENS) == 0        # boolean mask on the rhythm grid
    raw = []
    for t in np.nonzero(beat_mask)[0]:
        live = {c for c in range(C.N_CELLS) if G[t, c]}
        lo = lowest(live)
        if not lo:
            continue
        (c,) = lo
        raw.append((int(t), c, TU.BASS_FRAC[c]))
    notes: list[Note] = []
    for i, (t, c, f) in enumerate(raw):
        end = min(t + C.BEAT_GENS, len(G))
        if notes and notes[-1].freq == f and notes[-1].off_gen == t:     # tie repeated pitch
            prev = notes[-1]
            notes[-1] = Note("bass", prev.cell, f, prev.on_gen, end, prev.vel)
        else:
            notes.append(Note("bass", c, f, t, end, float(I[t])))
    return notes


def build(auto: dict) -> list[Note]:
    G, Gh, I = auto["G"], auto["G_hist"], auto["I"]
    notes = bars_notes(G, I) + pad_notes(G, Gh, I) + bass_notes(G, I)
    order = {"bars": 0, "pad": 1, "bass": 2}
    notes.sort(key=lambda n: (n.on_gen, order[n.voice], n.cell))
    return notes


# ------------------------------------------------------------------ fragment rejection
MIN_NOTE = int(0.040 * C.FS)
MIN_REST = int(0.020 * C.FS)


def fragment_report(notes: list[Note]) -> dict:
    problems = []
    for n in notes:
        if n.off - n.on < MIN_NOTE:
            problems.append(f"short note {n}")
        if n.off_gen > C.N_GENS:
            problems.append(f"note past the last generation {n}")
        if n.off > C.N_SAMPLES - C.FS:          # at least 1 s of file after every note end
            problems.append(f"note truncated by file end {n}")
    by_voice: dict[str, list[Note]] = {}
    for n in notes:
        by_voice.setdefault(n.voice, []).append(n)
    min_rest_same_pitch = {}
    for v, ns in by_voice.items():
        # repeated pitches in one voice
        by_pitch: dict[Fraction, list[Note]] = {}
        for n in ns:
            by_pitch.setdefault(n.freq, []).append(n)
        rest_min = None
        for f, group in by_pitch.items():
            group.sort(key=lambda n: n.on)
            for a, b in zip(group, group[1:]):
                rest = b.on - a.off
                rest_min = rest if rest_min is None else min(rest_min, rest)
                if rest < 0:
                    problems.append(f"overlap on one pitch in {v}: {a} / {b}")
                elif rest < MIN_REST:
                    problems.append(f"rest {rest} samples < 20 ms between repeats in {v}: {a} / {b}")
        min_rest_same_pitch[v] = rest_min
    # monophonic voice: no overlapping events at all
    bass = sorted(by_voice.get("bass", []), key=lambda n: n.on)
    for a, b in zip(bass, bass[1:]):
        if b.on < a.off:
            problems.append(f"bass overlap {a} / {b}")
    # each automaton cell is itself monophonic inside the polyphonic voices
    for v in ("bars", "pad"):
        for c in range(C.N_CELLS):
            cs = sorted((n for n in by_voice.get(v, []) if n.cell == c), key=lambda n: n.on)
            for a, b in zip(cs, cs[1:]):
                if b.on < a.off:
                    problems.append(f"cell overlap {v} {c}")
    durs = [n.off - n.on for n in notes]
    return {
        "pass": not problems,
        "problems": problems[:20],
        "n_notes": {v: len(ns) for v, ns in by_voice.items()},
        "shortest_note_ms": 1000.0 * min(durs) / C.FS,
        "shortest_rest_between_repeats_ms": {
            v: (None if r is None else 1000.0 * r / C.FS) for v, r in min_rest_same_pitch.items()},
        "last_note_end_s": max(n.off for n in notes) / C.FS,
        "file_end_s": C.N_SAMPLES / C.FS,
    }
