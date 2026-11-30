"""Stage 2 — cotton rag paper height field with raking illumination."""
from __future__ import annotations

import numpy as np
import skia
from scipy import ndimage


def _fibres(h: int, w: int, rng: np.random.Generator, n: int) -> np.ndarray:
    """Short curved cotton fibres stroked with skia and accumulated."""
    surf = skia.Surface(w, h)
    c = surf.getCanvas()
    c.clear(skia.ColorTRANSPARENT)
    paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                       StrokeCap=skia.Paint.kRound_Cap,
                       BlendMode=skia.BlendMode.kPlus)
    xs = rng.uniform(-40, w + 40, n)
    ys = rng.uniform(-40, h + 40, n)
    lens = rng.lognormal(np.log(26), 0.55, n)
    ang = rng.uniform(0, np.pi, n)
    bend = rng.normal(0, 0.35, n)
    widths = rng.uniform(0.6, 1.5, n)
    alphas = rng.uniform(10, 34, n).astype(int)
    for x, y, L, a, b, wd, al in zip(xs, ys, lens, ang, bend, widths, alphas):
        dx, dy = np.cos(a) * L / 2, np.sin(a) * L / 2
        mx, my = x - dy * b, y + dx * b  # bow the fibre sideways
        p = skia.Path()
        p.moveTo(x - dx, y - dy)
        p.quadTo(mx, my, x + dx, y + dy)
        paint.setStrokeWidth(float(wd))
        paint.setColor(skia.Color4f(1, 1, 1, al / 255.0))
        c.drawPath(p, paint)
    return surf.makeImageSnapshot().toarray()[..., 3].astype(np.float32) / 255.0


def paper_height(h: int, w: int, seed: int) -> np.ndarray:
    """Normalised (zero-mean, unit-std) paper surface height."""
    rng = np.random.default_rng(seed)
    hgt = np.zeros((h, w), np.float32)
    # multi-scale Gaussian cotton noise: fine tooth -> broad cockle
    for sigma, weight in [(0.7, 0.30), (1.8, 0.28), (4.5, 0.18), (12.0, 0.12), (42.0, 0.12)]:
        n = ndimage.gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), sigma)
        hgt += weight * n / (n.std() + 1e-8)
    fib = ndimage.gaussian_filter(_fibres(h, w, rng, 9000), 0.6)
    hgt += 0.55 * (fib - fib.mean()) / (fib.std() + 1e-8)
    hgt -= hgt.mean()
    hgt /= hgt.std()
    return hgt


def raking_light(height: np.ndarray, azimuth_deg: float = 225.0,
                 strength: float = 0.022) -> np.ndarray:
    """Multiplicative illumination from a low light at ``azimuth`` (image
    coords, 225 deg = from the upper-left). Returns ~1 +/- strength."""
    smooth = ndimage.gaussian_filter(height, 0.8)
    gy, gx = np.gradient(smooth)
    az = np.deg2rad(azimuth_deg)
    lx, ly = np.cos(az), np.sin(az)  # direction *towards* the light
    # slopes facing the light are brighter
    s = -(gx * lx + gy * ly)
    s /= (np.abs(s).std() * 3 + 1e-8)
    return 1.0 + strength * np.tanh(s * 1.5)
