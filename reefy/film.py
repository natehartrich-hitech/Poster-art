"""Stage 3 — lens, negative and C-type print, in optical order.

1. depth of field (circular aperture, blur stack keyed on camera depth)
2. lens: soft vignette and faint aperture ghosts from shooting into the sun
3. multi-scale red-orange halation from everything over 0.85
4. log-exposure grain (two Gaussian scales, clumped, dye-cloud colour)
5. warm C-type S-curve rolled smoothly into [18, 242]
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

from .geom import FOCUS_Z

LO, HI = 18.0, 242.0


def disc_kernel(r: float) -> np.ndarray:
    R = int(np.ceil(r + 1))
    y, x = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
    d = np.sqrt(x * x + y * y)
    k = np.clip(r + 0.5 - d, 0, 1)
    return k / k.sum()


def depth_of_field(img: np.ndarray, depth: np.ndarray, k_inf: float, rmax: float = 10.0):
    coc = np.clip(k_inf * np.abs(1 - FOCUS_Z / np.maximum(depth, 0.1)), 0, rmax)
    levels = [0.0, 1.0, 2.0, 3.2, 4.6, 6.4, 8.4, rmax]
    stack = []
    for r in levels:
        if r < 0.5:
            stack.append(img)
            continue
        k = disc_kernel(r)
        stack.append(np.stack([signal.fftconvolve(img[..., c], k, mode="same") for c in range(3)], -1))
    out = np.zeros_like(img)
    idx = np.clip(np.searchsorted(levels, coc, side="right") - 1, 0, len(levels) - 2)
    lo = np.asarray(levels)[idx]
    hi = np.asarray(levels)[idx + 1]
    w = ((coc - lo) / (hi - lo))[..., None].astype(np.float32)
    for i in range(len(levels) - 1):
        m = idx == i
        if np.any(m):
            out[m] = stack[i][m] * (1 - w[m]) + stack[i + 1][m] * w[m]
    return out.astype(np.float32), coc


def lens(img: np.ndarray, sun_xy, f_px: float):
    N = img.shape[0]
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32) + 0.5
    c = N / 2
    r2 = ((xx - c) ** 2 + (yy - c) ** 2) / f_px ** 2
    vig = (1 + r2) ** -2
    img = img * (vig ** 0.55)[..., None]
    # aperture ghosts on the line from the sun through the optical centre
    sx, sy = sun_xy
    ghosts = [(0.55, 0.050, (0.30, 0.55, 0.40), 0.020), (1.05, 0.032, (0.55, 0.30, 0.55), 0.028),
              (1.55, 0.090, (0.40, 0.45, 0.25), 0.010), (0.25, 0.018, (0.70, 0.45, 0.25), 0.030)]
    k = N / 2048
    for (t, rad, rgb, gain) in ghosts:
        gx = c + t * (c - sx)
        gy = c + t * (c - sy)
        R = rad * N
        d = np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2)
        disc = np.clip((R - d) / (2.5 * k), 0, 1) * (0.6 + 0.4 * (d / R) ** 2)
        img = img + disc[..., None] * (gain * np.asarray(rgb, np.float32))
    return img


def halation(img: np.ndarray, thresh: float = 0.85, strength: float = 0.42):
    N = img.shape[0]
    k = N / 2048
    lum = img @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    exc = np.maximum(lum - thresh, 0)
    exc = exc / (1 + exc / 12.0)          # the emulsion saturates
    halo = (0.34 * ndimage.gaussian_filter(exc, 3 * k) + 0.30 * ndimage.gaussian_filter(exc, 11 * k)
            + 0.22 * ndimage.gaussian_filter(exc, 34 * k) + 0.14 * ndimage.gaussian_filter(exc, 95 * k))
    tint = np.array([1.0, 0.36, 0.13], np.float32)
    return img + strength * halo[..., None] * tint, halo


def grain_field(N: int, seed: int):
    rng = np.random.default_rng(seed)
    k = N / 2048

    def g(s):
        a = ndimage.gaussian_filter(rng.standard_normal((N, N)).astype(np.float32), s * k)
        return a / a.std()

    shared = 0.66 * g(0.65) + 0.34 * g(1.7)
    clump = 1 + 0.22 * g(9.0)
    chans = []
    for _ in range(3):
        own = 0.66 * g(0.75) + 0.34 * g(1.9)
        chans.append((0.78 * shared + 0.22 * own) * clump)
    return np.stack(chans, -1).astype(np.float32)


# C-type print curve: asymmetric logistic in log2 exposure.
MID = 0.18
K_LO, K_HI = 1.02, 0.64
CHAN_E0 = np.array([0.20, 0.33, 0.40], np.float32)   # warm print balance


def print_curve(img: np.ndarray, grain: np.ndarray | None, amp: float = 0.13):
    e = np.log2(np.maximum(img, 1e-5) / MID)
    if grain is not None:
        lum_e = np.log2(np.maximum(img @ np.array([0.2126, 0.7152, 0.0722], np.float32), 1e-5) / MID)
        w = np.exp(-((lum_e + 1.3) / 2.6) ** 2) * 0.85 + 0.15   # peaks in the mid-shadows
        w = w * (1 - 0.7 / (1 + np.exp(-(lum_e - 3.0) * 1.5)))  # restrained in clean highlights
        e = e + amp * w[..., None] * grain
    e0 = CHAN_E0
    blend = 1 / (1 + np.exp(-(e - e0)))
    k = K_LO + (K_HI - K_LO) * blend
    y = 1 / (1 + np.exp(-k * (e - e0)))
    # violet-black Dmax: shadows sit a touch higher in red and blue
    toe = np.array([0.006, 0.000, 0.012], np.float32)
    y = y + toe * (1 - y) ** 6
    return LO + (HI - LO) * np.clip(y, 0, 1)


def board_tooth(N: int, seed: int):
    """Sleeve board fibre: a faint multiplicative tooth (≈ ±1 %)."""
    rng = np.random.default_rng(seed + 5)
    k = N / 2048
    a = ndimage.gaussian_filter(rng.standard_normal((N, N)).astype(np.float32), [0.8 * k, 2.6 * k])
    b = ndimage.gaussian_filter(rng.standard_normal((N, N)).astype(np.float32), 6 * k)
    t = 0.7 * a / a.std() + 0.3 * b / b.std()
    return (1 + 0.011 * t).astype(np.float32)
