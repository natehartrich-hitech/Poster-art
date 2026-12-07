"""Seeded, vectorised value noise with analytic derivatives, and
footprint-filtered fBm (each octave fades out before it reaches Nyquist)."""
from __future__ import annotations

import numpy as np

_M = np.uint32(0x27D4EB2D)


def _hash(ix: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    h = (ix.astype(np.int64) * 374761393 + iz.astype(np.int64) * 668265263
         + seed * 2246822519) & 0xFFFFFFFF
    h = h.astype(np.uint32)
    h = (h ^ (h >> np.uint32(15))) * _M
    h = h ^ (h >> np.uint32(13))
    h = h * np.uint32(0x165667B1)
    h = h ^ (h >> np.uint32(16))
    return (h.astype(np.float32) / np.float32(4294967295.0)) * 2.0 - 1.0


def vnoise(x: np.ndarray, z: np.ndarray, seed: int = 0, deriv: bool = False):
    """Quintic value noise in [-1, 1]; optionally (v, dv/dx, dv/dz)."""
    x = np.asarray(x, np.float64)
    z = np.asarray(z, np.float64)
    ix = np.floor(x)
    iz = np.floor(z)
    fx = (x - ix).astype(np.float32)
    fz = (z - iz).astype(np.float32)
    ix = ix.astype(np.int64)
    iz = iz.astype(np.int64)
    a = _hash(ix, iz, seed)
    b = _hash(ix + 1, iz, seed)
    c = _hash(ix, iz + 1, seed)
    d = _hash(ix + 1, iz + 1, seed)
    ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    uz = fz * fz * fz * (fz * (fz * 6 - 15) + 10)
    k1 = b - a
    k2 = c - a
    k3 = a - b - c + d
    v = a + k1 * ux + k2 * uz + k3 * ux * uz
    if not deriv:
        return v
    dux = 30 * fx * fx * (fx * (fx - 2) + 1)
    duz = 30 * fz * fz * (fz * (fz - 2) + 1)
    return v, dux * (k1 + k3 * uz), duz * (k2 + k3 * ux)


def nyquist_weight(wavelength, footprint):
    """1 while the octave is well resolved, smoothly 0 by the Nyquist limit."""
    r = np.asarray(footprint, np.float32) * 2.0 / np.float32(wavelength)
    t = np.clip((r - 0.35) / 0.65, 0.0, 1.0)
    return 1.0 - t * t * (3 - 2 * t)


def fbm(x, z, base_wl, octaves, footprint, seed=0, gain=0.5, lac=2.03,
        deriv=False, rot=0.5):
    """Footprint-filtered fBm. ``footprint`` (same units as x) may be an array.

    Returns (value, dvx, dvz, lost_variance); the variance of the octaves that
    were filtered out is reported so shading can fold it into roughness.
    """
    v = np.zeros(np.shape(x), np.float32)
    gx = np.zeros_like(v)
    gz = np.zeros_like(v)
    lost = np.zeros_like(v)
    amp = 1.0
    wl = base_wl
    c, s = np.cos(rot), np.sin(rot)
    xx, zz = np.asarray(x, np.float64), np.asarray(z, np.float64)
    for o in range(octaves):
        w = nyquist_weight(wl, footprint)
        if np.all(w <= 0):
            lost += (amp ** 2) * 0.2
            amp *= gain
            wl /= lac
            continue
        fq = 1.0 / wl
        if deriv:
            n, nx, nz = vnoise(xx * fq, zz * fq, seed + o * 101, True)
            ca, sa = np.cos(o * rot), np.sin(o * rot)
            # chain rule back through the accumulated domain rotation
            gx += amp * w * fq * (nx * ca + nz * sa)
            gz += amp * w * fq * (-nx * sa + nz * ca)
        else:
            n = vnoise(xx * fq, zz * fq, seed + o * 101)
        v += amp * w * n
        lost += (1 - w) * (amp ** 2) * 0.2
        amp *= gain
        wl /= lac
        # rotate the domain between octaves to break lattice alignment
        xx, zz = xx * c - zz * s + 17.3, xx * s + zz * c - 9.1
    if deriv:
        return v, gx, gz, lost
    return v, lost
