"""Stage 5 — deterministic gates and 1:1 review views."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image
from scipy import ndimage

from . import figures as Fg
from .typeset import FONT_DIR

LUMA = np.array([0.2126, 0.7152, 0.0722])


def _lin(c8):
    c = np.asarray(c8, np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def rel_lum(rgb8):
    return _lin(rgb8) @ LUMA


def wcag(a, b):
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


def lap_std(gray):
    return float(ndimage.laplace(gray.astype(np.float64)).std())


def text_contrast(img8, photo, mask, ring=(4, 16)):
    """Median type luminance vs the median of a ring of photo around it."""
    inside = mask > 0.9
    if inside.sum() < 10:
        return 0.0, 0.0
    d = ndimage.distance_transform_edt(mask < 0.05)
    around = (d > ring[0]) & (d < ring[1])
    fg = rel_lum(np.median(img8[inside], 0))
    bgv = rel_lum(img8[around])
    bg_med = float(np.median(bgv))
    bg_p90 = float(np.percentile(bgv, 90))
    return wcag(fg, bg_med), wcag(fg, bg_p90)


def boxes(cam):
    """1:1 crop boxes from the scene geometry."""
    N = cam.size
    P = Fg.HAM_PLANE
    sx, sy, _ = cam.project(P.point([Fg.E1 - 0.1, Fg.E2 + 0.1], [0.3, 1.5]))
    focal = (int(sx[0]), int(sy[1]) - 40, int(sx[1]), int(sy[0]) + 60)
    sun_x, sun_y = cam.sun_screen()
    focal = (min(focal[0], int(sun_x) - 80), min(focal[1], int(sun_y) - 80), focal[2], focal[3])
    sand = (int(0.30 * N), int(0.80 * N), int(0.30 * N) + 640, N)
    trunk = (int(0.72 * N), int(0.34 * N), int(0.72 * N) + 420, int(0.34 * N) + 420)
    shore = (int(0.06 * N), int(0.555 * N), int(0.06 * N) + 720, int(0.555 * N) + 260)
    return {"focal": focal, "sand": sand, "trunk": trunk, "shore": shore}


def run(img8, photo, tmasks, alpha, cam, out_dir, fonts, write_views=True):
    N = img8.shape[0]
    gates = {}
    lo, hi = int(img8.min()), int(img8.max())
    gates["bounds_18_242"] = {"min": lo, "max": hi, "pass": lo >= 18 and hi <= 242}
    n0 = int((img8 == 0).sum())
    n255 = int((img8 == 255).sum())
    gates["no_pure_black_white"] = {"zeros": n0, "full": n255, "pass": n0 == 0 and n255 == 0}
    Y = img8.astype(np.float64) @ LUMA
    p001, p999 = float(np.percentile(Y, 0.1)), float(np.percentile(Y, 99.9))
    gates["dmax_shadow_depth"] = {"p0.1_luma": round(p001, 1), "target": [18, 30],
                                  "pass": 18 <= p001 <= 30}
    gates["highlight_reach"] = {"p99.9_luma": round(p999, 1), "pass": 225 <= p999 <= 242}
    sil = alpha > 0.98
    sil_luma = float(np.median(Y[sil]))
    gates["silhouette_not_crushed"] = {"median_luma": round(sil_luma, 1),
                                       "pass": 20 < sil_luma < 60}

    bx = boxes(cam)
    tex = {}
    for k, (x0, y0, x1, y1) in bx.items():
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(N, x1), min(N, y1)
        tex[k] = round(lap_std(Y[y0:y1, x0:x1]), 2)
    gates["surface_texture_laplacian_std"] = {**tex, "floor": 2.0,
                                              "pass": all(v >= 2.0 for v in tex.values())}

    tc = {}
    ok = True
    floors = {"title": 4.5, "subtitle": 4.5, "catalog": 4.5}
    for name, m in tmasks.items():
        med, p90 = text_contrast(img8, photo, m)
        tc[name] = {"vs_median": round(med, 2), "vs_p90": round(p90, 2), "floor": floors[name]}
        ok &= med >= floors[name] and p90 >= 3.0
    gates["text_contrast_wcag"] = {**tc, "pass": bool(ok)}

    # type sits in open sky / sand, never touching a silhouette
    occ = alpha > 0.5
    clear = {}
    for name, m in tmasks.items():
        d = ndimage.distance_transform_edt(m < 0.5)
        clear[name] = round(float(d[occ].min()), 1) if occ.any() else 9999.0
    gates["type_clear_of_silhouettes"] = {**clear, "floor_px": 24, "pass": all(v >= 24 for v in clear.values())}

    # thumbnail legibility: title still separates at 160 px
    th = np.asarray(Image.fromarray(img8).resize((160, 160), Image.LANCZOS))
    tm = np.asarray(Image.fromarray((tmasks["title"] * 255).astype(np.uint8)).resize((160, 160), Image.BOX)) / 255.0
    med, _ = text_contrast(th, None, tm, ring=(1.0, 3.0)) if (tm > 0.9).sum() >= 10 else (0.0, 0.0)
    gates["thumb160_title_contrast"] = {"ratio": round(med, 2), "floor": 3.0, "pass": med >= 3.0}

    font_ok = all(os.path.dirname(os.path.realpath(f)) == FONT_DIR for f in fonts) and \
        os.path.exists(os.path.join(FONT_DIR, "OFL-fraunces.txt"))
    gates["bundled_fonts_only"] = {"fonts": sorted({os.path.basename(f) for f in fonts}), "pass": font_ok}

    if write_views:
        for k, (x0, y0, x1, y1) in bx.items():
            Image.fromarray(img8[max(0, y0):min(N, y1), max(0, x0):min(N, x1)]).save(
                os.path.join(out_dir, f"crop_{k}_1to1.png"))
        ty = np.where(tmasks["title"].max(1) > 0)[0]
        sy = np.where(tmasks["subtitle"].max(1) > 0)[0]
        tx = np.where((tmasks["title"] + tmasks["subtitle"]).max(0) > 0)[0]
        Image.fromarray(img8[max(0, ty[0] - 40):sy[-1] + 40, max(0, tx[0] - 40):tx[-1] + 40]).save(
            os.path.join(out_dir, "crop_type_1to1.png"))
        cy = np.where(tmasks["catalog"].max(1) > 0)[0]
        cx = np.where(tmasks["catalog"].max(0) > 0)[0]
        Image.fromarray(img8[cy[0] - 30:min(N, cy[-1] + 30), cx[0] - 30:min(N, cx[-1] + 30)]).save(
            os.path.join(out_dir, "crop_catalog_1to1.png"))
        Image.fromarray(th).save(os.path.join(out_dir, "thumb_160.png"))
        Image.fromarray(img8).resize((512, 512), Image.LANCZOS).save(os.path.join(out_dir, "thumb_512.png"))

    return {"size": N, "crops": {k: list(v) for k, v in bx.items()}, "gates": gates,
            "pass": all(g["pass"] for g in gates.values())}
