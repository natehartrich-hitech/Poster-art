"""Boolean-cut quality metrics shared by the geometry search and the audit.

* cut pieces / counter islands  — shard sizes created by the XOR cut
* crossing angles              — where the ball edge crosses a letter contour
  at a shallow angle the separating wedge thins to nothing and the letter's
  edge reads as lost (cream knockout melting into cream paper)
* clearances                   — uncut letters vs the ball, letters vs the tips
"""
from __future__ import annotations

import numpy as np
import skia
from scipy import ndimage

from .raster import mask


def _components(m):
    lab, n = ndimage.label(m > 0.5)
    if n == 0:
        return []
    return ndimage.sum(np.ones_like(lab), lab, range(1, n + 1)).astype(int).tolist()


def crossing_angles(ball_m: np.ndarray, glyph_m: np.ndarray, sigma: float = 2.0):
    """Angle (deg, 0 = tangent, 90 = perpendicular) at each place the ball
    outline crosses the glyph outline, from the normals of smoothed masks."""
    b = ndimage.gaussian_filter(ball_m.astype(np.float32), sigma)
    g = ndimage.gaussian_filter(glyph_m.astype(np.float32), sigma)
    both = (np.abs(b - 0.5) < 0.22) & (np.abs(g - 0.5) < 0.22)
    if not both.any():
        return []
    by, bx = np.gradient(b)
    gy, gx = np.gradient(g)
    nb = np.hypot(bx, by) + 1e-9
    ng = np.hypot(gx, gy) + 1e-9
    cosang = np.abs((bx * gx + by * gy) / (nb * ng))
    theta = np.degrees(np.arccos(np.clip(cosang, 0, 1)))
    lab, n = ndimage.label(ndimage.binary_dilation(both, iterations=2))
    out = []
    for i in range(1, n + 1):
        sel = (lab == i) & both
        if sel.sum() >= 3:
            out.append(float(np.median(theta[sel])))
    return out


def _opening(m: np.ndarray, r: float) -> np.ndarray:
    """Morphological opening by a disk of radius r, via two distance transforms."""
    core = ndimage.distance_transform_edt(m) > r
    return ndimage.distance_transform_edt(~core) <= r


def _thin(m: np.ndarray, r: float) -> np.ndarray:
    """Parts of a region too narrow to hold a disk of radius r."""
    return m & ~_opening(m, r)


def cut_thin_parts(ball_m: np.ndarray, glyph_m: np.ndarray, r: float = 10.0,
                   near: int = 36) -> list:
    """Areas of thin necks/wedges *created by the cut*: regions of the four XOR
    zones (knockout, navy, orange, paper) that cannot hold a disk of radius r,
    excluding narrowness the letters or the ball already had on their own, and
    only near where both outlines run. Catches what an angle test misses: an
    edge passing close to a counter (neck) or just shy of a corner (wedge)."""
    zones = [glyph_m & ball_m, glyph_m & ~ball_m, ball_m & ~glyph_m, ~ball_m & ~glyph_m]
    thin = np.zeros_like(ball_m)
    for z in zones:
        thin |= _thin(z, r)
    inherent = _thin(glyph_m, r) | _thin(~glyph_m, r) | _thin(ball_m, r) | _thin(~ball_m, r)
    edge_b = ball_m ^ ndimage.binary_erosion(ball_m)
    edge_g = glyph_m ^ ndimage.binary_erosion(glyph_m)
    near_b = ndimage.distance_transform_edt(~edge_b) <= near
    near_g = ndimage.distance_transform_edt(~edge_g) <= near
    cut = thin & ~inherent & near_b & near_g
    return sorted(_components(cut), reverse=True)


def xor_metrics(ball: skia.Path, glyph_paths: list, tips: list, w: int, h: int,
                band: tuple[int, int] | None = None) -> dict:
    """Metrics for the ball/title XOR. ``band`` limits rasterisation rows."""
    y0, y1 = band if band else (0, h)
    sh = skia.Matrix()
    sh.setTranslate(0, -y0)
    hh = y1 - y0

    def r(p):
        q = skia.Path()
        p.transform(sh, q)
        return mask(q, w, hh)

    bm = r(ball) > 0.5
    dist_ball = ndimage.distance_transform_edt(~bm)
    all_g = np.zeros_like(bm)
    worst_piece, min_island, min_angle = 10 ** 9, 10 ** 9, 90.0
    uncut_clear, tip_clear = 10 ** 9, 10 ** 9
    per_letter = []
    for gp in glyph_paths:
        gm = r(gp) > 0.5
        all_g |= gm
        inside = _components(gm & bm)
        outside = _components(gm & ~bm)
        if inside and outside:
            worst_piece = min(worst_piece, min(inside + outside))
            angs = crossing_angles(bm, gm)
            if angs:
                min_angle = min(min_angle, min(angs))
            # orange enclosed by the cut letter (counter islands)
            orange = bm & ~gm
            lab, n = ndimage.label(orange)
            if n > 1:
                ar = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
                ar = np.delete(ar, ar.argmax())
                min_island = min(min_island, int(ar.min()))
        elif not inside:
            uncut_clear = min(uncut_clear, float(dist_ball[gm].min()))
        ys, xs = np.nonzero(gm)
        for tx, ty in tips:
            d = np.hypot(xs - tx, ys + y0 - ty).min()
            tip_clear = min(tip_clear, float(d))
        per_letter.append((len(inside), len(outside)))
    thin = cut_thin_parts(bm, all_g)
    return {"worst_piece": worst_piece, "min_island": min_island,
            "cut_thin_max": thin[0] if thin else 0, "cut_thin_parts": thin[:6],
            "min_cross_angle": round(min_angle, 1), "uncut_clearance": uncut_clear,
            "tip_clearance": round(tip_clear, 1), "per_letter": per_letter}


THIN_LIMIT = 200  # px; a clean 45-60 deg crossing leaves ~100-160 px of acute wedge


def score(m: dict) -> float:
    """Worst normalised margin across all XOR constraints (>= 1 passes)."""
    return min(m["worst_piece"] / 8000.0, m["min_island"] / 400.0,
               m["min_cross_angle"] / 24.0, m["uncut_clearance"] / 24.0,
               m["tip_clearance"] / 40.0,
               THIN_LIMIT / max(m["cut_thin_max"], 1))
