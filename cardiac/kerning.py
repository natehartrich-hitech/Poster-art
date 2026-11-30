"""Stage 3 diagnostics: collision proof (EDT) and perceived optical area per pair.

This module never moves glyphs. It measures; adjustments are set by hand in
``compose.TITLE_KERN`` after looking at the strip it renders.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .raster import mask
from .typeset import Glyph


def _glyph_masks(glyphs: list[Glyph], pad: int = 8):
    bounds = [g.bounds for g in glyphs]
    x0 = int(min(b.left() for b in bounds)) - pad
    y0 = int(min(b.top() for b in bounds)) - pad
    x1 = int(max(b.right() for b in bounds)) + pad
    y1 = int(max(b.bottom() for b in bounds)) + pad
    w, h = x1 - x0, y1 - y0
    ms = []
    for g in glyphs:
        p = type(g.path)(g.path)
        p.offset(-x0, -y0)
        ms.append(mask(p, w, h))
    return ms, (x0, y0, w, h)


def pair_report(glyphs: list[Glyph], cap_px: float, baseline: float,
                depth_frac: float = 0.30) -> list[dict]:
    """For each neighbouring pair: minimum ink-to-ink distance (EDT) and the
    mean clamped white gap inside the cap band (optical area / cap height)."""
    ms, (x0, y0, w, h) = _glyph_masks(glyphs)
    top = int(round(baseline - cap_px - y0))
    bot = int(round(baseline - y0))
    depth = depth_frac * cap_px
    out = []
    for i in range(len(glyphs) - 1):
        a, b = ms[i] > 0.5, ms[i + 1] > 0.5
        dist_to_a = ndimage.distance_transform_edt(~a)
        min_d = float(dist_to_a[b].min()) if b.any() else float("inf")
        overlap = int((a & b).sum())
        gaps = []
        for y in range(max(top, 0), min(bot, h)):
            ra = np.nonzero(a[y])[0]
            lb = np.nonzero(b[y])[0]
            if len(ra) == 0 or len(lb) == 0:
                gaps.append(depth)
                continue
            gaps.append(min(max(lb.min() - ra.max(), 0), depth))
        out.append({
            "pair": glyphs[i].char + glyphs[i + 1].char,
            "min_gap_px": round(min_d, 2),
            "overlap_px": overlap,
            "optical_area": round(float(np.mean(gaps)) / cap_px, 4),
        })
    return out


def strip(lines: list[tuple[list[Glyph], list[dict]]], path: str,
          ink=(24, 33, 58), paper=(241, 234, 219)) -> None:
    """Render title lines at 1:1 display scale with per-pair annotations."""
    rows = []
    for glyphs, rep in lines:
        ms, (x0, y0, w, h) = _glyph_masks(glyphs, pad=40)
        cov = np.clip(sum(ms), 0, 1)
        img = np.empty((h, w, 3), np.float32)
        for c in range(3):
            img[..., c] = paper[c] * (1 - cov) + ink[c] * cov
        im = Image.fromarray(img.astype(np.uint8))
        d = ImageDraw.Draw(im)
        for i, r in enumerate(rep):
            ra = glyphs[i].bounds.right() - x0
            lb = glyphs[i + 1].bounds.left() - x0
            xm = (ra + lb) / 2
            d.line([(xm, h - 34), (xm, h - 22)], fill=(198, 63, 26), width=2)
            d.text((xm - 30, h - 18), f"{r['pair']} {r['optical_area']:.3f}",
                   fill=(198, 63, 26))
        rows.append(im)
    W = max(r.width for r in rows)
    H = sum(r.height for r in rows)
    sheet = Image.new("RGB", (W, H), paper)
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    sheet.save(path)
