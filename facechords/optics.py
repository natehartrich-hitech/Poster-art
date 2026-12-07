"""Stage 3 — lens, shake, emulsion and print, in optical order, on linear HDR.

1. depth of field per depth layer (circular aperture, thin-lens CoC)
2. hand shake on the ambient exposure only (the flash froze the rest)
3. halation: warm red-orange bloom from highlights above 0.85
4. colour-negative -> C-type print curve, rolled inside [18, 242]
5. clumped dye-cloud grain, strongest in the mid-shadows
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

LO = np.array([18.6, 19.4, 22.0], np.float32)    # print Dmax, a touch cool
HI = np.array([241.0, 237.5, 228.0], np.float32)  # warm paper white


def disc_kernel(diam: float) -> np.ndarray:
    r = diam / 2
    n = int(np.ceil(r)) + 1
    y, x = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32)
    # 4x4 supersampled coverage so tiny discs stay round and normalised
    k = np.zeros_like(x)
    for dy in (-0.375, -0.125, 0.125, 0.375):
        for dx in (-0.375, -0.125, 0.125, 0.375):
            k += (np.hypot(x + dx, y + dy) <= r)
    k /= k.sum()
    return k


def conv(img, k):
    if img.ndim == 2:
        return signal.fftconvolve(img, k, mode="same").astype(np.float32)
    return np.stack([signal.fftconvolve(img[..., c], k, mode="same") for c in range(img.shape[-1])], -1).astype(np.float32)


def shake_kernel(length_px=7.0, seed=5) -> np.ndarray:
    """A short, curved hand-shake path, denser where the hand lingered."""
    rng = np.random.default_rng(seed)
    n = int(length_px * 6) + 8
    k = np.zeros((n * 2 + 1, n * 2 + 1), np.float32)
    ang = rng.uniform(0, np.pi)
    x = y = 0.0
    pts = []
    for i in range(400):
        t = i / 399
        a = ang + 1.1 * np.sin(2.3 * t + 0.4)
        x += np.cos(a) * length_px / 400
        y += np.sin(a) * length_px / 400
        pts.append((x, y, 1.0 + 1.5 * np.exp(-((t - 0.08) / 0.1) ** 2)))
    cx = np.mean([p[0] for p in pts])
    cy = np.mean([p[1] for p in pts])
    for x, y, wgt in pts:
        xi, yi = x - cx + n, y - cy + n
        x0, y0 = int(np.floor(xi)), int(np.floor(yi))
        fx, fy = xi - x0, yi - y0
        k[y0, x0] += wgt * (1 - fx) * (1 - fy)
        k[y0, x0 + 1] += wgt * fx * (1 - fy)
        k[y0 + 1, x0] += wgt * (1 - fx) * fy
        k[y0 + 1, x0 + 1] += wgt * fx * fy
    k = ndimage.gaussian_filter(k, 0.5)
    return k / k.sum()


def natural_vignette(shape, focal_px=2389.33, power=2.5):
    """cos^n falloff of a compact 28 mm lens (n a little under the ideal 4)."""
    h, w = shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(x + 0.5 - w / 2, y + 0.5 - h / 2)
    return (np.cos(np.arctan(r / focal_px)) ** power)[..., None]


def halation(lin, thresh=0.85):
    """Light that passes the emulsion, reflects off the base and re-exposes
    the red layer first: a warm halo, wider than it is bright."""
    Y = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    ex = np.clip(Y - thresh, 0, None)
    ex = ex / (1 + 0.08 * ex)              # very hot sources saturate the base
    glow = (0.50 * ndimage.gaussian_filter(ex, 5) + 0.32 * ndimage.gaussian_filter(ex, 16)
            + 0.18 * ndimage.gaussian_filter(ex, 46))
    tint = np.array([1.0, 0.34, 0.10], np.float32)
    return lin + 0.62 * glow[..., None] * tint


def print_curve(lin, exposure=1.0):
    """Negative + C-type paper as a Hill curve per channel (smooth toe and
    shoulder that never reach the rails), with a little crossover: the red
    layer is slightly softer, so highlights warm and shadows cool."""
    L = np.maximum(lin * exposure, 0)
    gamma = np.array([1.40, 1.45, 1.49], np.float32)
    mid = np.array([0.210, 0.218, 0.236], np.float32)
    y = L ** gamma / (L ** gamma + mid ** gamma)
    return LO + (HI - LO) * y


def grain(disp, seed=11, strength=1.0):
    """Two-scale clumped grain, luminance weighted: strongest in the
    mid-shadows, restrained in clean highlights, faint in the toe."""
    rng = np.random.default_rng(seed)
    h, w, _ = disp.shape
    Y = (disp @ np.array([0.2126, 0.7152, 0.0722], np.float32) - LO.mean()) / (HI.mean() - LO.mean())
    amp = 0.25 + 0.95 * np.exp(-((Y - 0.30) / 0.22) ** 2)
    amp *= 1 - 0.55 * np.clip((Y - 0.70) / 0.30, 0, 1)
    amp *= 0.55 + 0.45 * np.clip(Y / 0.06, 0, 1)

    def field(s1, s2):
        a = ndimage.gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), s1)
        b = ndimage.gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), s2)
        a /= a.std()
        b /= b.std()
        return 0.62 * a + 0.38 * b

    lum = field(0.65, 1.7)
    out = disp.copy()
    for c, sc in enumerate((1.05, 0.95, 1.25)):           # blue layer grainiest
        n = 0.72 * lum + 0.28 * field(0.7, 1.9)
        out[..., c] += strength * 5.2 * sc * amp * n
    return out


def soft_rails(x, lo=LO, hi=HI, knee=4.0):
    """C1 roll-off into [lo, hi] so grain never clips."""
    x = np.asarray(x, np.float32)
    lo_k, hi_k = lo + knee, hi - knee
    below = x < lo_k
    above = x > hi_k
    y = x.copy()
    y = np.where(below, lo + knee * np.exp((x - lo_k) / knee), y)
    y = np.where(above, hi - knee * np.exp(-(x - hi_k) / knee), y)
    return y
