"""Small skia path helpers (Catmull-Rom splines, strokes, rasterisation)."""
from __future__ import annotations

import numpy as np
import skia


def spline(pts, closed=False, tension=0.5) -> skia.Path:
    """Centripetal-ish Catmull-Rom through pts, as cubic Béziers."""
    P = [np.asarray(p, float) for p in pts]
    path = skia.Path()
    path.moveTo(*P[0])
    n = len(P)
    rng = range(n) if closed else range(n - 1)
    for i in rng:
        p0 = P[(i - 1) % n] if (closed or i > 0) else P[i]
        p1, p2 = P[i], P[(i + 1) % n]
        p3 = P[(i + 2) % n] if (closed or i + 2 < n) else P[(i + 1) % n]
        c1 = p1 + (p2 - p0) * tension / 3
        c2 = p2 - (p3 - p1) * tension / 3
        path.cubicTo(*c1, *c2, *p2)
    if closed:
        path.close()
    return path


def poly(pts, closed=True) -> skia.Path:
    p = skia.Path()
    p.moveTo(*pts[0])
    for q in pts[1:]:
        p.lineTo(*q)
    if closed:
        p.close()
    return p


def stroke(path: skia.Path, width: float, dash=None, cap=skia.Paint.kButt_Cap) -> skia.Path:
    paint = skia.Paint(Style=skia.Paint.kStroke_Style, StrokeWidth=width,
                       StrokeCap=cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True)
    if dash:
        paint.setPathEffect(skia.DashPathEffect.Make(list(dash), 0.0))
    out = skia.Path()
    paint.getFillPath(path, out)
    return out


def raster(path: skia.Path, w: int, h: int, matrix: skia.Matrix | None = None) -> np.ndarray:
    surf = skia.Surface(w, h)
    c = surf.getCanvas()
    c.clear(skia.ColorTRANSPARENT)
    if matrix is not None:
        c.concat(matrix)
    c.drawPath(path, skia.Paint(Color=skia.ColorWHITE, AntiAlias=True))
    return surf.makeImageSnapshot().toarray()[..., 3].astype(np.float32) / 255.0


def op(a, b, kind):
    r = skia.Op(a, b, kind)
    return r if r is not None else skia.Path()


UNION = skia.PathOp.kUnion_PathOp
DIFF = skia.PathOp.kDifference_PathOp
INTERSECT = skia.PathOp.kIntersect_PathOp


def ellipse(cx, cy, rx, ry) -> skia.Path:
    p = skia.Path()
    p.addOval(skia.Rect.MakeLTRB(cx - rx, cy - ry, cx + rx, cy + ry))
    return p


def rrect(l, t, r, b, rad) -> skia.Path:
    p = skia.Path()
    p.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(l, t, r, b), rad, rad))
    return p
