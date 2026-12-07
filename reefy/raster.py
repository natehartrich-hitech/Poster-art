"""Skia rasterisation helpers (coverage masks in float32)."""
from __future__ import annotations

import numpy as np
import skia


def draw_mask(size_wh, items, aa=True) -> np.ndarray:
    """``items``: iterable of (skia.Matrix | None, skia.Path, mode) where mode
    is 'add' (draw) or 'cut' (clear)."""
    w, h = size_wh
    surf = skia.Surface(w, h)
    c = surf.getCanvas()
    c.clear(skia.ColorTRANSPARENT)
    add = skia.Paint(Color=skia.ColorWHITE, AntiAlias=aa)
    cut = skia.Paint(Color=skia.ColorWHITE, AntiAlias=aa, BlendMode=skia.BlendMode.kDstOut)
    for m, p, mode in items:
        c.save()
        if m is not None:
            c.concat(m)
        c.drawPath(p, add if mode == "add" else cut)
        c.restore()
    arr = surf.makeImageSnapshot().toarray()
    return arr[..., 3].astype(np.float32) / 255.0


def group_items(group, matrix, keys=None, mode="add"):
    return [(matrix, p, mode) for p in group.all(keys)]
