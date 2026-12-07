#!/usr/bin/env python3
"""REEFY — *Semi-Conscious*: a 2048 x 2048 1970s reggae LP front sleeve.

    python3 -m reefy.render              # full render + audit -> out/reefy/
    python3 -m reefy.render --size 1024  # quick preview (same pipeline)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from PIL import Image
from scipy import ndimage

from . import figures as Fg
from . import film
from .audit import run as audit
from .geom import Camera
from .ground import Ground
from .raster import draw_mask, group_items
from .shade import Shader, down2
from .sky import Sky
from .typeset import LOADED, Font, placed

SEED = 1976
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "reefy")
CREAM = np.array([238.0, 221.0, 184.0], np.float32)
EXPOSURE = 0.80
SATURATION = 1.14

# lengthwise woven bands on the bed, rim -> belly (natural cotton between dyes)
BANDS = [((0.95, 0.74, 0.48), 0.12), ((0.85, 0.20, 0.08), 0.07), ((0.95, 0.74, 0.48), 0.05),
         ((0.95, 0.62, 0.14), 0.07), ((0.95, 0.74, 0.48), 0.05), ((0.30, 0.48, 0.14), 0.07),
         ((0.95, 0.74, 0.48), 0.57)]


def shadow_map():
    x0, z0, res = -6.5, 2.0, 0.008
    W, H = int(13 / res), int(12.5 / res)
    G = np.array([[1 / res, 0, -x0 / res], [0, 1 / res, -z0 / res], [0, 0, 1]])
    items = []
    for g in (Fg.build_trunk(), Fg.build_hammock(), Fg.build_sleeper()):
        items += group_items(g, g.plane.shadow_matrix(G), keys=[k for k in g.parts if k != "finger_gap"])
    sh = draw_mask((W, H), items)
    # penumbra of the real 0.53° sun at ~1 m from the caster: ≈ 3 cm
    return ndimage.gaussian_filter(sh, 3.8), (x0, z0, res)


def band_rgb(q):
    edges = np.cumsum([0] + [w for _, w in BANDS])
    edges = edges / edges[-1]
    out = np.zeros(q.shape + (3,), np.float32)
    for i, (rgb, _) in enumerate(BANDS):
        a = np.clip((q - edges[i]) / 0.012 + 0.5, 0, 1) * np.clip((edges[i + 1] - q) / 0.012 + 0.5, 0, 1)
        out += a[..., None] * np.asarray(rgb, np.float32)
    return out


def plane_coords(cam, plane, N):
    M = np.array(plane.screen_matrix(cam).get9()).reshape(3, 3)
    Mi = np.linalg.inv(M)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64) + 0.5
    q = np.einsum("ij,jhw->ihw", Mi, np.stack([xx, yy, np.ones_like(xx)]))
    return q[0] / q[2], q[1] / q[2]


def silhouettes(cam: Camera, sh: Shader):
    N = cam.size
    N2 = 2 * N
    cam2 = Camera(N2)
    trunk, crown = Fg.build_trunk(), Fg.build_crown()
    ham, body = Fg.build_hammock(), Fg.build_sleeper()
    mT = trunk.plane.screen_matrix(cam2)
    mH = ham.plane.screen_matrix(cam2)
    k = N / 2048

    m_trunk = draw_mask((N2, N2), group_items(trunk, mT))
    m_crown = draw_mask((N2, N2), group_items(crown, mT, ["crown", "frond"]))
    m_leaf = draw_mask((N2, N2), group_items(crown, mT, ["leaf"]))
    m_fabric = draw_mask((N2, N2), group_items(ham, mH, ["fabric"]))
    m_rope = draw_mask((N2, N2), group_items(ham, mH, ["rope"]))
    m_fringe = draw_mask((N2, N2), group_items(ham, mH, ["fringe"]))
    m_body = draw_mask((N2, N2), group_items(body, mH, ["body"]))
    m_arm = draw_mask((N2, N2), group_items(body, mH, ["arm"]) + group_items(body, mH, ["finger_gap"], "cut"))
    m_hat = draw_mask((N2, N2), group_items(body, mH, ["hat"]))

    layers = []   # (coverage at N, rgb at N) painted back to front
    # palm trunk with ring-scar relief carried into the bevel normals
    col_t, n_t, _ = sh.shade(m_trunk, 70 * k, (0.34, 0.25, 0.20), rim_gain=0.9, rim_power=2.6)
    s_t, h_t = plane_coords(cam, trunk.plane, N)
    ring = Fg.trunk_ring(np.clip(h_t, 0, 9)).astype(np.float32)
    rough = ndimage.gaussian_filter(np.random.default_rng(SEED + 9).standard_normal((N, N)).astype(np.float32), [5 * k, 0.9 * k])
    rough /= rough.std()
    col_t = col_t * (0.90 + 0.16 * ring + 0.12 * rough)[..., None]
    # sand piled round the base: the last few cm of trunk sink into it
    sink = np.clip((h_t - 0.005) / 0.06, 0, 1).astype(np.float32)
    layers.append((down2(m_trunk) * sink, col_t))
    leaf_tr = (0.55, 0.42, 0.10)
    col_c, _, _ = sh.shade(m_crown, 6 * k, (0.22, 0.18, 0.14), rim_gain=0.8)
    layers.append((down2(m_crown), col_c))
    col_l, _, _ = sh.shade(m_leaf, 3.5 * k, (0.20, 0.19, 0.11), rim_gain=0.75, trans_rgb=leaf_tr, trans_gain=0.55)
    layers.append((down2(m_leaf), col_l))

    # hammock: ropes, fabric with backlit woven bands, fringe, sleeper, hat
    col_r, _, _ = sh.shade(m_rope, 4 * k, (0.40, 0.32, 0.24), rim_gain=1.0, trans_rgb=(0.9, 0.55, 0.25), trans_gain=0.18)
    layers.append((down2(m_rope), col_r))
    # the sleeper lies inside the pocket: the near wall of fabric hides the
    # body below the rim, the trailing arm hangs over it in front
    m_all = np.maximum.reduce([m_body, m_fabric, m_fringe, m_arm, m_hat, m_rope])
    col_b, _, _ = sh.shade(m_body, 18 * k, (0.30, 0.20, 0.16), rim_gain=1.15, normal_mask=m_all)
    layers.append((down2(m_body), col_b))
    col_f, _, _ = sh.shade(m_fabric, 18 * k, (0.40, 0.31, 0.24), rim_gain=0.85, normal_mask=m_all)
    s_h, h_h = plane_coords(cam, ham.plane, N)
    rim_h = Fg.rim(s_h)
    q = np.clip((rim_h - h_h) / np.maximum(rim_h - Fg.belly(s_h), 0.02), 0, 1)
    t = np.clip((s_h - Fg.E1) / Fg.BED, 0, 1)
    # gathered creases fanning out from the ends, where the cloth bunches
    endp = np.maximum(1 - t / 0.30, 0) ** 1.5 + np.maximum(1 - (1 - t) / 0.30, 0) ** 1.5
    fold = 0.5 + 0.5 * np.cos(2 * np.pi * (q * (2.5 + 7.0 * endp) + 0.3 * np.sin(6 * t)))
    weave = 0.85 + 0.15 * (np.sin(2 * np.pi * s_h / 0.011) * np.sin(2 * np.pi * h_h / 0.011)) ** 2
    behind = ndimage.gaussian_filter(down2(m_body), 4.0 * k)   # sleeper seen through the cloth
    thin_cloth = 0.30 * np.exp(-q / 0.22) + 0.12 + 0.10 * endp
    glow = thin_cloth * (1 - 0.88 * behind) * weave * (0.55 + 0.45 * fold) * sh.prox
    col_f = col_f * (0.92 + 0.10 * fold)[..., None] + band_rgb(q) * (0.95 * glow)[..., None]
    layers.append((down2(m_fabric), col_f))
    col_fr, _, _ = sh.shade(m_fringe, 2.5 * k, (0.40, 0.32, 0.24), rim_gain=0.8, trans_rgb=(0.95, 0.60, 0.28), trans_gain=0.20)
    layers.append((down2(m_fringe), col_fr))
    col_a, _, _ = sh.shade(m_arm, 14 * k, (0.30, 0.20, 0.16), rim_gain=1.15, normal_mask=np.maximum(m_arm, m_body))
    layers.append((down2(m_arm), col_a))
    col_h, _, _ = sh.shade(m_hat, 8 * k, (0.50, 0.40, 0.24), rim_gain=1.0, trans_rgb=(1.0, 0.62, 0.22), trans_gain=0.40)
    layers.append((down2(m_hat), col_h))
    return layers


def set_type(N: int):
    k = N / 2048
    black = Font("Fraunces-SoftBlack.ttf")
    ital = Font("Fraunces-SoftItalic.ttf")
    text = Font("Fraunces-Text.ttf")
    margin = 112 * k
    cap = 120 * k
    size = cap / (black.cap / black.upem)
    reefy, w1 = black.shape("REEFY", size, tracking=0.035)
    b = reefy.computeTightBounds()
    x0 = margin - b.left()
    base1 = margin + cap
    title = placed(reefy, x0, base1)
    isize = 0.42 * size
    sub, w2 = ital.shape("Semi-Conscious", isize, tracking=0.01)
    sb = sub.computeTightBounds()
    sub_p = placed(sub, margin - sb.left() + 4 * k, base1 + 74 * k)
    tsize = 25 * k / (text.cap / text.upem)
    cat, w3 = text.shape("STEREO  ·  TWL 7704", tsize, tracking=0.12)
    cb = cat.computeTightBounds()
    cat_p = placed(cat, N - margin - cb.right(), N - margin * 0.85)
    return {"title": title, "subtitle": sub_p, "catalog": cat_p}


def composite_type(rgb8: np.ndarray, paths: dict, tooth: np.ndarray, seed: int):
    """Reverse the type out of the photograph to the cream tint, on the board."""
    N = rgb8.shape[0]
    k = N / 2048
    masks = {}
    total = np.zeros((N, N), np.float32)
    for name, p in paths.items():
        m = down2(draw_mask((2 * N, 2 * N), [(None, _scaled(p, 2.0), "add")]))
        # surrounding dark ink spreads ~0.4 px into the knockout
        m = np.clip((ndimage.gaussian_filter(m, 0.55 * k) - 0.10) / 0.90, 0, 1)
        masks[name] = m
        total = np.maximum(total, m)
    rng = np.random.default_rng(seed + 77)
    mott = ndimage.gaussian_filter(rng.standard_normal((N, N)).astype(np.float32), 1.6 * k)
    mott = 1 + 0.018 * mott / mott.std()
    ink = CREAM[None, None, :] * (tooth * mott)[..., None]
    out = rgb8 * (1 - total[..., None]) + ink * total[..., None]
    return np.clip(out, film.LO, film.HI), masks


def _scaled(p, s):
    import skia
    q = skia.Path(p)
    q.transform(skia.Matrix.Scale(s, s))
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--ss", type=int, default=2, help="background supersampling")
    ap.add_argument("--no-audit", action="store_true")
    a = ap.parse_args()
    N = a.size
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    cam = Camera(N)

    islet = draw_mask((N, N), [(None, Fg.islet_path(cam), "add")])
    shadow, sxf = shadow_map()
    sky = Sky(cam, islet, SEED)
    bg, depth = Ground(cam, sky, shadow, sxf, a.ss, SEED).render()
    print(f"background {time.time() - t0:.1f}s")

    k = N / 2048
    bg, coc = film.depth_of_field(bg, depth, k_inf=2.3 * k, rmax=10.0 * k)
    sh = Shader(cam)
    img = bg
    alpha = np.zeros((N, N), np.float32)
    for cov, col in silhouettes(cam, sh):
        img = img * (1 - cov[..., None]) + col * cov[..., None]
        alpha = np.maximum(alpha, cov)
    print(f"silhouettes {time.time() - t0:.1f}s")

    img = img * EXPOSURE
    lum = (img @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
    img = np.maximum(lum + (img - lum) * SATURATION, 0)
    img = film.lens(img, cam.sun_screen(), cam.f)
    img, halo = film.halation(img)
    grain = film.grain_field(N, SEED)
    rgb = film.print_curve(img, grain)
    tooth = film.board_tooth(N, SEED)
    rgb = np.clip(film.LO + (rgb - film.LO) * tooth[..., None], film.LO, film.HI)
    photo = rgb.copy()
    rgb, tmasks = composite_type(rgb, set_type(N), tooth, SEED)
    print(f"print + type {time.time() - t0:.1f}s")

    out8 = np.round(rgb).astype(np.uint8)
    name = "semi_conscious.png" if N == 2048 else f"semi_conscious_{N}.png"
    Image.fromarray(out8).save(os.path.join(OUT, name), optimize=True)
    if not a.no_audit:
        rep = audit(out8, photo, tmasks, alpha, cam, OUT, fonts=LOADED, write_views=(N == 2048))
        with open(os.path.join(OUT, "audit.json"), "w") as f:
            json.dump(rep, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        print(json.dumps(rep["gates"], indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        print("ALL GATES PASS" if rep["pass"] else "GATE FAILURE")
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
