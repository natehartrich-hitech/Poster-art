"""Seeded smooth lattice noise, evaluated at arbitrary world coordinates."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

_SIZE = 512


class Lattice:
    def __init__(self, seed: int, smooth: float = 1.2):
        rng = np.random.default_rng(seed)
        g = rng.standard_normal((_SIZE, _SIZE)).astype(np.float32)
        g = ndimage.gaussian_filter(g, smooth, mode="wrap")
        self.g = (g - g.mean()) / g.std()
        # a random rotation + offset so octaves never align
        a = rng.uniform(0, 2 * np.pi)
        self.c, self.s = np.cos(a), np.sin(a)
        self.ox, self.oy = rng.uniform(0, _SIZE, 2)

    def __call__(self, x, y):
        xr = self.c * x - self.s * y + self.ox
        yr = self.s * x + self.c * y + self.oy
        return ndimage.map_coordinates(self.g, [np.mod(yr, _SIZE), np.mod(xr, _SIZE)],
                                       order=1, mode="grid-wrap").astype(np.float32)


def fbm(seed: int, x, y, octaves=4, lac=2.0, gain=0.5, stretch=(1.0, 1.0)):
    """Fractal sum. x, y in lattice cells at the base octave."""
    acc = np.zeros(np.shape(x), np.float32)
    amp, norm, fr = 1.0, 0.0, 1.0
    for o in range(octaves):
        acc += amp * Lattice(seed * 131 + o)(x * fr * stretch[0], y * fr * stretch[1])
        norm += amp * amp
        amp *= gain
        fr *= lac
    return acc / np.sqrt(norm)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)
