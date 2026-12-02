"""The three voices. Each has exactly one synthesis method:
bars = modal resonators struck by shaped noise, pad = additive partials,
bass = PolyBLEP sawtooth into a state-variable low-pass."""
from __future__ import annotations

import numpy as np

from . import config as C
from . import dsp
from . import tuning as TU

VOICE_CODE = {"bars": 1, "pad": 2, "bass": 3}
D4 = TU.CELL_HZ[0]
D3 = TU.PAD_HZ[0]


def rng_for(voice: str, index: int) -> np.random.Generator:
    return np.random.default_rng([C.SEED, VOICE_CODE[voice], index])


# ------------------------------------------------------------------ bars (modal)
def bar_modes(f: float, vel: float) -> list[tuple[float, float, float]]:
    """(frequency, T60, amplitude) of each mode below BAR_MODE_MAX_HZ."""
    t60 = C.BAR_T60_D4 * (f / D4) ** -0.35
    amps = (1.0, 0.28 * (0.45 + 0.55 * vel), 0.10 * vel)
    out = []
    for m, s, a in zip(C.BAR_MODES, C.BAR_MODE_T60_SCALE, amps):
        if m * f < C.BAR_MODE_MAX_HZ:
            out.append((m * f, t60 * s, a))
    return out


def bar_level(f: float, vel: float) -> float:
    return vel * (D4 / f) ** 0.25


def bar_tone(f: float, length: int, vel: float, rng: np.random.Generator,
             release: int = C.BAR_RELEASE) -> np.ndarray:
    n = np.arange(length)
    shape = np.zeros(C.BAR_BURST)
    k = np.arange(C.BAR_BURST)
    up = int(C.BAR_BURST * 0.375)
    shape = dsp.rise(k, up) * dsp.fall(k, C.BAR_BURST, C.BAR_BURST - up)
    burst = rng.standard_normal(C.BAR_BURST) * shape
    x = np.zeros(length)
    x[:C.BAR_BURST] = burst[:length]
    y = np.zeros(length)
    head = min(length, int(0.03 * C.FS))
    for fm, t60, a in bar_modes(f, vel):
        r = dsp.resonator(x, fm, t60)
        y += a * r / np.max(np.abs(r[:head]))
    env = dsp.rise(n, C.BAR_ATTACK) * dsp.fall(n, length, release)
    return bar_level(f, vel) * y * env


# ------------------------------------------------------------------ pad (additive)
def pad_partials(f: float, intensity: float) -> tuple[np.ndarray, np.ndarray]:
    K = int(np.floor(C.PAD_MAX_HZ / f))
    k = np.arange(1, K + 1)
    a = k ** -1.3 * np.where(k % 2 == 1, 1.0, 0.6) * np.exp(-(k - 1) * 0.06 * (1.0 + intensity))
    a = a * (1.0 - dsp.quintic((k * f - C.PAD_TAPER_HZ) / (C.PAD_MAX_HZ - C.PAD_TAPER_HZ)))
    return k * f, a / np.sqrt(np.sum(a * a) / 2.0)


def pad_level(f: float, intensity: float) -> float:
    return (1.0 - 0.45 * intensity) * (D3 / f) ** 0.3


def pad_tone(f: float, length: int, intensity: float, rng: np.random.Generator,
             release: int = C.PAD_RELEASE) -> np.ndarray:
    n = np.arange(length)
    freqs, amps = pad_partials(f, intensity)
    phases = rng.uniform(0.0, 2.0 * np.pi, len(freqs))
    y = np.zeros(length)
    w = 2.0 * np.pi / C.FS
    for fk, ak, pk in zip(freqs, amps, phases):
        y += ak * np.sin(w * fk * n + pk)
    env = (C.PAD_CHIFF_LEVEL * dsp.rise(n, C.PAD_CHIFF)
           + (1.0 - C.PAD_CHIFF_LEVEL) * dsp.rise(n, C.PAD_SWELL))
    env *= dsp.fall(n, length, release)
    return pad_level(f, intensity) * y * env


# ------------------------------------------------------------------ bass (subtractive)
BUTTER4_Q = (0.5411961, 1.3065630)


def bass_params(intensity: float) -> tuple[float, float, float]:
    fc_sus = 150.0 * 2.0 ** (2.3 * intensity)
    fc_peak = 900.0 * 2.0 ** (1.2 * intensity)       # open at note-on: a short "pluck"
    level = 0.55 + 0.45 * intensity
    return fc_sus, fc_peak, level


def bass_tones(specs: list[tuple[float, int, float, float, int]]) -> list[np.ndarray]:
    """Render many bass notes at once (the SVF recursion is vectorised across notes).
    specs: (f0, length, intensity, phase0, release)."""
    if not specs:
        return []
    L = max(s[1] for s in specs)
    X = np.zeros((len(specs), L))
    FC = np.zeros((len(specs), L))
    ENV = np.zeros((len(specs), L))
    for i, (f, length, inten, ph0, rel) in enumerate(specs):
        n = np.arange(length)
        fc_sus, fc_peak, level = bass_params(inten)
        X[i, :length] = dsp.polyblep_saw(n, f, ph0)
        sweep = 1.0 - dsp.rise(n, C.BASS_FILTER_SWEEP)
        FC[i, :length] = fc_sus + (fc_peak - fc_sus) * sweep
        FC[i, length:] = fc_sus
        ENV[i, :length] = level * dsp.rise(n, C.BASS_ATTACK) * dsp.fall(n, length, rel)
    Y = X
    for q in BUTTER4_Q:
        Y = dsp.svf_lowpass(Y, FC, q)
    Y *= ENV
    return [Y[i, :s[1]].copy() for i, s in enumerate(specs)]


# ------------------------------------------------------------------ stems
def render_stem(voice: str, notes, only_onsets: set | None = None) -> np.ndarray:
    """Stereo stem (2, N_SAMPLES) of one voice, rendered alone and dry. With only_onsets, only
    the notes starting at those samples are rendered (same code path, same per-note seeds)."""
    out = np.zeros((2, C.N_SAMPLES))
    vnotes = [(i, n) for i, n in enumerate(n for n in notes if n.voice == voice)
              if only_onsets is None or n.on in only_onsets]
    if voice == "bass":
        specs = []
        for i, nt in vnotes:
            specs.append((nt.hz, nt.off - nt.on, nt.vel, C.BASS_PHASE0,
                          C.FINAL_RING if nt.final else C.BASS_RELEASE))
        tones = bass_tones(specs)
        gl, gr = dsp.pan_gains(C.BASS_PAN)
        for (_, nt), y in zip(vnotes, tones):
            out[0, nt.on:nt.off] += gl * y
            out[1, nt.on:nt.off] += gr * y
        return out
    for i, nt in vnotes:
        rng = rng_for(voice, i)
        length = nt.off - nt.on
        if voice == "bars":
            y = bar_tone(nt.hz, length, nt.vel, rng, C.FINAL_RING if nt.final else C.BAR_RELEASE)
            gl, gr = dsp.pan_gains(C.bar_pan(nt.cell))
        else:
            y = pad_tone(nt.hz, length, nt.vel, rng, C.FINAL_RING if nt.final else C.PAD_RELEASE)
            gl, gr = dsp.pan_gains(C.pad_pan(nt.cell))
        out[0, nt.on:nt.off] += gl * y
        out[1, nt.on:nt.off] += gr * y
    return out


def probe(voice: str, f: float, seconds: float = 1.5, level: float = 0.5, index: int = 9999) -> np.ndarray:
    """A single isolated mono note of one voice (for pitch and alias verification)."""
    length = int(round(seconds * C.FS))
    rng = rng_for(voice, index)
    if voice == "bars":
        return bar_tone(f, length, level, rng)
    if voice == "pad":
        return pad_tone(f, length, level, rng)
    return bass_tones([(f, length, level, C.BASS_PHASE0, C.BASS_RELEASE)])[0]
