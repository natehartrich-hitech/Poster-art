"""Anti-aliased path rasterisation via skia into float32 coverage masks."""
from __future__ import annotations

import numpy as np
import skia


def mask(path: skia.Path, w: int, h: int, aa: bool = True) -> np.ndarray:
    surf = skia.Surface(w, h)
    c = surf.getCanvas()
    c.clear(skia.ColorTRANSPARENT)
    paint = skia.Paint(Color=skia.ColorWHITE, AntiAlias=aa)
    c.drawPath(path, paint)
    arr = surf.makeImageSnapshot().toarray()
    return arr[..., 3].astype(np.float32) / 255.0


def stroke_to_fill(path: skia.Path, width: float, join=skia.Paint.kRound_Join,
                   cap=skia.Paint.kRound_Cap, miter: float = 4.0) -> skia.Path:
    paint = skia.Paint(Style=skia.Paint.kStroke_Style, StrokeWidth=width,
                       StrokeJoin=join, StrokeCap=cap, StrokeMiter=miter,
                       AntiAlias=True)
    out = skia.Path()
    paint.getFillPath(path, out)
    return out
