"""Stage 5 — deterministic gates and review crops."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

from . import sleeve
from .typeset_check import font_report


def rel_lum(rgb):
    c = np.asarray(rgb, np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return c @ np.array([0.2126, 0.7152, 0.0722])


def contrast(a, b):
    la, lb = rel_lum(a), rel_lum(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def laplacian_std(img_u8, box):
    x0, y0, x1, y1 = box
    g = img_u8[y0:y1, x0:x1].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    return float(ndimage.laplace(g).std())


def run(img: np.ndarray, cov: np.ndarray, items, crops: dict, out_dir: str):
    g = {}
    lo, hi = int(img.min()), int(img.max())
    g["reflectance_bounds"] = dict(min=lo, max=hi, pass_=bool(lo >= 18 and hi <= 242))
    g["no_clipping"] = dict(zeros=int((img == 0).sum()), full=int((img == 255).sum()),
                            pass_=bool((img == 0).sum() == 0 and (img == 255).sum() == 0))
    lum = img.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    dmax = float(np.percentile(lum, 0.5))
    g["darkroom_dmax"] = dict(p0_5=dmax, pass_=bool(18 <= dmax <= 26))
    hl = float(np.percentile(lum, 99.9))
    g["highlight_ceiling"] = dict(p99_9=hl, pass_=bool(hl <= 242))

    tex = {}
    for name, box in crops.items():
        if name.startswith("type"):
            continue
        tex[name] = laplacian_std(img, box)
    g["surface_texture"] = dict(laplacian_std=tex, floor=2.0,
                                pass_=bool(all(v >= 2.0 for v in tex.values())))

    # legibility: median ink inside each line vs a 6-14 px ring around it
    rows = []
    for name, p, cap in items:
        m = sleeve.raster(p, img.shape[1], img.shape[0]) > 0.9
        dil = ndimage.binary_dilation(m, iterations=14) & ~ndimage.binary_dilation(m, iterations=6)
        fg = np.median(img[m], axis=0)
        bg = np.median(img[dil], axis=0)
        bg_hi = np.percentile(img[dil], 95, axis=0)
        rows.append(dict(item=name, cap_px=cap, fg=fg.tolist(), bg=bg.tolist(),
                         ratio=contrast(fg, bg), worst_ratio=contrast(fg, bg_hi)))
    g["type_contrast"] = dict(rows=rows, floor=7.0,
                              pass_=bool(all(r["worst_ratio"] >= 7.0 for r in rows)))
    ys, xs = np.nonzero(cov > 0.02)
    margin = int(min(xs.min(), ys.min(), img.shape[1] - 1 - xs.max(), img.shape[0] - 1 - ys.max()))
    g["type_margin"] = dict(px=margin, pass_=bool(margin >= 80))

    # thumbnail: does the title survive at streaming-tile size?
    th = np.asarray(Image.fromarray(img).resize((300, 300), Image.LANCZOS)).astype(np.float32)
    cm = np.asarray(Image.fromarray((cov * 255).astype(np.uint8)).resize((300, 300), Image.BOX)) > 140
    if cm.any():
        ring = ndimage.binary_dilation(cm, iterations=3) & ~ndimage.binary_dilation(cm, iterations=1)
        r = contrast(np.median(th[cm], 0), np.median(th[ring], 0))
    else:
        r = 0.0
    g["thumbnail_300"] = dict(type_ratio=r, pass_=bool(r >= 3.0))
    g["fonts"] = font_report()
    g["_all_pass"] = all(v.get("pass_", True) for v in g.values() if isinstance(v, dict))
    return g
