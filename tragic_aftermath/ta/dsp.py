"""Low-level, band-limited, click-free building blocks."""
from __future__ import annotations

import numpy as np
from scipy import signal

from . import config as C


def quintic(t):
    """C2 smoothstep q(t) = t^3 (t (6t - 15) + 10), clamped to [0, 1]."""
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def rise(n: np.ndarray, length: int) -> np.ndarray:
    """0 -> 1 over `length` samples (n = integer samples since the start)."""
    return quintic(n / float(length))


def fall(n: np.ndarray, end: int, length: int) -> np.ndarray:
    """1 -> 0 over the last `length` samples before `end`."""
    return quintic((end - n) / float(length))


def gen_ramp(n_samples: int, g0: int, g1: int, up: bool) -> np.ndarray:
    """Whole-file quintic gain ramp between two generation boundaries."""
    n = np.arange(n_samples)
    a, b = C.gen_sample(g0), C.gen_sample(g1)
    t = (n - a) / float(b - a)
    return quintic(t) if up else 1.0 - quintic(t)


# ------------------------------------------------------------------ oscillators
def polyblep_saw(n: np.ndarray, f0: float, phase0: float = 0.0) -> np.ndarray:
    """Band-limited sawtooth. Phase is computed from the integer sample index (no accumulation),
    and the 2-sample PolyBLEP residual is subtracted at each wrap."""
    dt = f0 / C.FS
    ph = np.mod(n * dt + phase0, 1.0)
    y = 2.0 * ph - 1.0
    m = ph < dt
    x = ph[m] / dt
    y[m] -= x + x - x * x - 1.0
    m = ph > 1.0 - dt
    x = (ph[m] - 1.0) / dt
    y[m] -= x * x + x + x + 1.0
    return y


# ------------------------------------------------------------------ filters
def svf_lowpass(x: np.ndarray, cutoff: np.ndarray, q: float) -> np.ndarray:
    """Topology-preserving-transform state-variable filter (Zavalishin), low-pass output.
    x and cutoff are (voices, samples); the recursion runs over time, vectorised over voices."""
    x = np.atleast_2d(x)
    cutoff = np.broadcast_to(np.atleast_2d(cutoff), x.shape)
    g = np.tan(np.pi * np.clip(cutoff, 10.0, 0.45 * C.FS) / C.FS)
    k = 1.0 / q
    a1 = 1.0 / (1.0 + g * (g + k))
    a2 = g * a1
    a3 = g * a2
    ic1 = np.zeros(x.shape[0])
    ic2 = np.zeros(x.shape[0])
    y = np.empty_like(x)
    for i in range(x.shape[1]):
        v3 = x[:, i] - ic2
        v1 = a1[:, i] * ic1 + a2[:, i] * v3
        v2 = ic2 + a2[:, i] * ic1 + a3[:, i] * v3
        ic1 = 2.0 * v1 - ic1
        ic2 = 2.0 * v2 - ic2
        y[:, i] = v2
    return y


def resonator(x: np.ndarray, f: float, t60: float) -> np.ndarray:
    """Two-pole modal resonator: impulse response r^n sin((n+1) theta) / sin(theta), so its
    ringing frequency is exactly f."""
    theta = 2.0 * np.pi * f / C.FS
    r = np.exp(-6.907755278982137 / (t60 * C.FS))
    return signal.lfilter([1.0], [1.0, -2.0 * r * np.cos(theta), r * r], x)


def highpass_dc(x: np.ndarray, hz: float = C.DC_HPF_HZ) -> np.ndarray:
    sos = signal.butter(2, hz, btype="highpass", fs=C.FS, output="sos")
    return signal.sosfilt(sos, x, axis=-1)


def band_masks(freqs: np.ndarray, centers) -> np.ndarray:
    """Complementary raised-cosine weights on a log-frequency axis: one row per octave band,
    rows sum to exactly 1 at every frequency."""
    centers = np.asarray(centers, dtype=float)
    lf = np.log2(np.maximum(freqs, 1e-3))
    lc = np.log2(centers)
    W = np.zeros((len(centers), len(freqs)))
    for b in range(len(centers)):
        if b == 0:
            W[b] = np.where(lf <= lc[0], 1.0, 0.0)
        if b == len(centers) - 1:
            W[b] = np.where(lf >= lc[-1], 1.0, W[b])
        if b > 0:
            lo = lc[b - 1]
            m = (lf > lo) & (lf <= lc[b])
            W[b][m] = np.sin(0.5 * np.pi * (lf[m] - lo) / (lc[b] - lo)) ** 2
        if b < len(centers) - 1:
            hi = lc[b + 1]
            m = (lf > lc[b]) & (lf < hi)
            W[b][m] = np.cos(0.5 * np.pi * (lf[m] - lc[b]) / (hi - lc[b])) ** 2
    return W


def pan_gains(p: float) -> tuple[float, float]:
    """Constant-power pan, p in [-1, 1]."""
    th = (p + 1.0) * np.pi / 4.0
    return float(np.cos(th)), float(np.sin(th))
