"""Stage 5 — deposit spot inks onto the paper height field, then roll the
result into [16, 246] with a C1-continuous toe and shoulder."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

FLOOR, CEIL = 16.0, 246.0
TOE_KNEE, SHOULDER_KNEE = 34.0, 228.0
R_MIN = 6.0  # deepest reflectance an infinitely dense ink layer can reach


def tone_curve(x: np.ndarray) -> np.ndarray:
    """Identity on [TOE_KNEE, SHOULDER_KNEE]; exponential roll-offs outside it
    that meet the line with matching value and slope (C1) and approach 16/246
    asymptotically, so nothing clips flat."""
    x = np.asarray(x, np.float64)
    a = TOE_KNEE - FLOOR
    b = CEIL - SHOULDER_KNEE
    y = x.copy()
    lo = x < TOE_KNEE
    hi = x > SHOULDER_KNEE
    y[lo] = FLOOR + a * np.exp((x[lo] - TOE_KNEE) / a)
    y[hi] = CEIL - b * np.exp(-(x[hi] - SHOULDER_KNEE) / b)
    return y


def inverse_tone_curve(y):
    y = np.asarray(y, np.float64)
    a = TOE_KNEE - FLOOR
    b = CEIL - SHOULDER_KNEE
    x = y.copy()
    lo = y < TOE_KNEE
    hi = y > SHOULDER_KNEE
    x[lo] = TOE_KNEE + a * np.log((y[lo] - FLOOR) / a)
    x[hi] = SHOULDER_KNEE - b * np.log((CEIL - y[hi]) / b)
    return x


def optical_density(target_rgb, paper_rgb) -> np.ndarray:
    """OD per channel so a solid layer on flat paper prints ``target_rgb``
    (both given as *final* post-curve sRGB values)."""
    t = inverse_tone_curve(np.array(target_rgb, np.float64))
    p = inverse_tone_curve(np.array(paper_rgb, np.float64))
    return -np.log((t - R_MIN) / (p - R_MIN))


def mesh_tooth(h: int, w: int, period: float = 3.4, angle_deg: float = 22.5) -> np.ndarray:
    """Silkscreen mesh: woven thread modulation of the ink film, in [-1, 1]."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    th = np.deg2rad(angle_deg)
    u = xx * np.cos(th) + yy * np.sin(th)
    v = -xx * np.sin(th) + yy * np.cos(th)
    return (np.sin(2 * np.pi * u / period) * np.sin(2 * np.pi * v / period)).astype(np.float32)


def rough_edges(cov: np.ndarray, rng: np.random.Generator, amount: float = 0.22) -> np.ndarray:
    """Perturb only the anti-aliased edge band so squeegee edges wander by a
    fraction of a pixel; solid interiors and bare paper are untouched."""
    n = ndimage.gaussian_filter(rng.standard_normal(cov.shape).astype(np.float32), 1.2)
    n /= n.std() + 1e-8
    edge = 4.0 * cov * (1.0 - cov)
    return np.clip(cov + amount * edge * n, 0.0, 1.0)


def deposit(paper_rgb, height, light, layers, seed: int, albedo=None):
    """Subtractive Beer-Lambert stack.

    layers: list of (coverage[h,w], od[3]) printed in order.
    Each layer:  R <- r_min + (R - r_min) * ((1-c) + c * exp(-od * film))
    where ``film`` thins in paper valleys and carries the mesh tooth.
    Returns float64 pre-curve RGB.
    """
    h, w = height.shape
    rng = np.random.default_rng(seed)
    pre_paper = inverse_tone_curve(np.array(paper_rgb, np.float64))
    R = np.broadcast_to(pre_paper, (h, w, 3)).astype(np.float64).copy()
    tooth = mesh_tooth(h, w)
    valley = np.clip(-height, 0, None)  # deep paper valleys starve the squeegee
    peak = np.clip(height, 0, None)
    inked = np.zeros((h, w), np.float32)
    for i, (cov, od) in enumerate(layers):
        cov = rough_edges(cov, rng)
        film = 1.0 + 0.035 * tooth - 0.05 * valley + 0.02 * peak
        trans = np.exp(-np.asarray(od)[None, None, :] * film[..., None])
        c = cov[..., None].astype(np.float64)
        R = R_MIN + (R - R_MIN) * ((1.0 - c) + c * trans)
        inked = np.maximum(inked, cov)
    # raking light acts on the whole surface; a screen-ink film largely
    # flattens the tooth, so solid ink shows only a trace of the paper
    shade = 1.0 + (light - 1.0) * (1.0 - 0.85 * inked)
    if albedo is not None:  # cotton flecks: hidden under opaque ink
        shade = shade * (1.0 - (1.0 - albedo) * (1.0 - inked))
    R = R * shade[..., None]
    return R, inked


def to_uint8(pre: np.ndarray) -> np.ndarray:
    return np.round(tone_curve(pre)).astype(np.uint8)
