"""Stage 2 — cotton rag paper height field with raking illumination."""
from __future__ import annotations

import numpy as np
import skia
from scipy import ndimage


def _fibres(h: int, w: int, rng: np.random.Generator, n: int) -> np.ndarray:
    """Short, fine cotton fibres stroked with skia and accumulated. Kept short
    and faint: long strokes under raking light read as crumple lines."""
    surf = skia.Surface(w, h)
    c = surf.getCanvas()
    c.clear(skia.ColorTRANSPARENT)
    paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                       StrokeCap=skia.Paint.kRound_Cap,
                       BlendMode=skia.BlendMode.kPlus)
    xs = rng.uniform(-20, w + 20, n)
    ys = rng.uniform(-20, h + 20, n)
    lens = rng.lognormal(np.log(7.0), 0.45, n)
    ang = rng.uniform(0, np.pi, n)
    bend = rng.normal(0, 0.45, n)
    widths = rng.uniform(0.45, 1.0, n)
    alphas = rng.uniform(8, 22, n).astype(int)
    for x, y, L, a, b, wd, al in zip(xs, ys, lens, ang, bend, widths, alphas):
        dx, dy = np.cos(a) * L / 2, np.sin(a) * L / 2
        mx, my = x - dy * b, y + dx * b
        p = skia.Path()
        p.moveTo(x - dx, y - dy)
        p.quadTo(mx, my, x + dx, y + dy)
        paint.setStrokeWidth(float(wd))
        paint.setColor(skia.Color4f(1, 1, 1, al / 255.0))
        c.drawPath(p, paint)
    return surf.makeImageSnapshot().toarray()[..., 3].astype(np.float32) / 255.0


def paper_height(h: int, w: int, seed: int) -> np.ndarray:
    """Normalised (zero-mean, unit-std) paper surface height: felted cotton
    mottling (multi-scale Gaussian noise, strongest at 2-6 px) plus short fibres."""
    rng = np.random.default_rng(seed)
    hgt = np.zeros((h, w), np.float32)
    for sigma, weight in [(0.7, 0.22), (2.2, 0.34), (5.5, 0.26), (14.0, 0.10), (44.0, 0.08)]:
        n = ndimage.gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), sigma)
        hgt += weight * n / (n.std() + 1e-8)
    fib = ndimage.gaussian_filter(_fibres(h, w, rng, 16000), 0.5)
    hgt += 0.22 * (fib - fib.mean()) / (fib.std() + 1e-8)
    hgt -= hgt.mean()
    hgt /= hgt.std()
    return hgt


def flecks(h: int, w: int, seed: int, n: int = 420) -> np.ndarray:
    """Albedo multiplier for sparse cotton inclusions (tiny warm-dark specks)."""
    rng = np.random.default_rng(seed)
    surf = skia.Surface(w, h)
    c = surf.getCanvas()
    c.clear(skia.ColorTRANSPARENT)
    paint = skia.Paint(AntiAlias=True, BlendMode=skia.BlendMode.kPlus)
    for x, y, r, al in zip(rng.uniform(0, w, n), rng.uniform(0, h, n),
                           rng.uniform(0.5, 1.5, n), rng.uniform(40, 110, n)):
        paint.setColor(skia.Color4f(1, 1, 1, al / 255.0))
        c.drawCircle(float(x), float(y), float(r), paint)
    a = surf.makeImageSnapshot().toarray()[..., 3].astype(np.float32) / 255.0
    return 1.0 - 0.10 * a


def raking_light(height: np.ndarray, azimuth_deg: float = 225.0,
                 strength: float = 0.016) -> np.ndarray:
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
