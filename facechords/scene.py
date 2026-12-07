"""Stage 2 assembly: ray-cast every layer in row bands at supersampled
resolution, composite premultiplied by depth, and box-downsample.

The flash exposure and the ambient (porch bulb, emitters) exposure are kept
apart all the way to the optics stage, because the camera drags the shutter:
the flash freezes the subject while the ambient light smears with hand shake.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import ndimage

from . import fixtures, jeans, wall
from .camera import OUT_PX, Camera
from .layout import JEANS_W, Layout
from .wall import BULB_POWER, BULB_RGB, FLASH_POWER, FLASH_RGB

DENIM_SHEEN = 0.22


def down(a, ss):
    if ss == 1:
        return a
    h, w = a.shape[:2]
    return a.reshape(h // ss, ss, w // ss, ss, *a.shape[2:]).mean(axis=(1, 3))


def local(cam, P):
    P = np.asarray(P, float) - cam.W0
    return np.array([P @ cam.t, P[1], P @ cam.n])


def shade_textured(lay, X, Y, idx, w0, tex_a, tex_alb, tex_N, height=None, ao=None, metal=None,
                   sheen=0.0, spec_rough=90.0):
    """Sample a plane texture at pixels idx, light it with flash + bulb."""
    cam = lay.cam
    u, v, _ = cam.hit_plane(X[idx], Y[idx], JEANS_W)
    tx = ((u - lay.u_jeans) * 1000 + jeans.X0) * jeans.PX - 0.5
    ty = ((lay.v_pin - v) * 1000 + jeans.Y0) * jeans.PX - 0.5
    co = [ty, tx]

    def S(a):
        return ndimage.map_coordinates(a, co, order=1, mode="constant", cval=0.0)

    a = S(tex_a)
    alb = np.stack([S(tex_alb[..., c]) for c in range(3)], -1)
    N = np.stack([S(tex_N[..., c]) for c in range(3)], -1)
    N[..., 2] = np.where(np.linalg.norm(N, axis=-1) < 1e-3, 1.0, N[..., 2])
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    hh = S(height) / 1000 if height is not None else 0.0
    occ = S(ao) if ao is not None else 1.0
    met = S(metal) if metal is not None else 0.0
    w = w0 + hh
    P = np.stack([u, v, np.broadcast_to(w, u.shape)], -1)
    C = local(cam, np.zeros(3))
    V = C - P
    V /= np.linalg.norm(V, axis=-1, keepdims=True)
    ndv = np.clip((N * V).sum(-1), 0, 1)
    fres = (1 - ndv) ** 4

    def light(Lpos, power, wrap):
        Ld = Lpos - P
        r2 = (Ld * Ld).sum(-1)
        Ld = Ld / np.sqrt(r2)[..., None]
        ndl = (N * Ld).sum(-1)
        dif = np.clip((ndl + wrap) / (1 + wrap), 0, None) * power / r2
        Hh = Ld + V
        Hh /= np.linalg.norm(Hh, axis=-1, keepdims=True)
        spec = np.clip((N * Hh).sum(-1), 0, 1) ** spec_rough * power / r2 * 6.0
        return dif, ndl, spec, r2

    Fl = local(cam, cam.F)
    df, ndf, sf, _ = light(Fl, FLASH_POWER, 0.25)
    D = cam.world(u, v, w) - cam.F
    beam = (D[..., 2] / np.linalg.norm(D, axis=-1)) ** 8
    df, sf = df * beam, sf * beam
    db, ndb, sb, r2b = light(lay.bulb, BULB_POWER, 0.15)
    # cloth asperity scattering: fibres glow at grazing view under a light
    rim_b = fres * np.clip(ndb + 0.35, 0, None) * BULB_POWER / r2b * 1.6
    flash = alb * (df * occ * (1 + sheen * fres))[..., None] + (sf * met)[..., None] * np.array([1.0, 0.82, 0.62])
    bulb = alb * ((db * occ + rim_b * sheen * 4))[..., None] + (sb * met)[..., None] * np.array([1.0, 0.75, 0.5])
    return a, flash * FLASH_RGB, bulb * BULB_RGB


def flash_shadow(lay, J, u, v, w=0.010, pen_mm=2.2):
    """Visibility of the flash at wall points (u, v): sample the jeans/pins
    coverage where the ray to the flash crosses the line plane."""
    cam = lay.cam
    Fl = local(cam, cam.F)
    s = (JEANS_W - w) / (Fl[2] - w)
    uq = u + s * (Fl[0] - u)
    vq = v + s * (Fl[1] - v)
    tx = ((uq - lay.u_jeans) * 1000 + jeans.X0) * jeans.PX - 0.5
    ty = ((lay.v_pin - vq) * 1000 + jeans.Y0) * jeans.PX - 0.5
    occ = ndimage.map_coordinates(J._shadow_soft, [ty, tx], order=1, mode="constant", cval=0.0)
    occ = np.maximum(occ, fixtures.line_shadow(lay, uq, vq, pen_mm / 1000))
    return 1 - 0.965 * occ


def render(ss: int = 2, band: int = 512, verbose=True):
    t0 = time.time()
    size = OUT_PX * ss
    cam = Camera(size)
    lay = Layout(cam)
    J = jeans.build()
    J._shadow_soft = ndimage.gaussian_filter(J.shadow_alpha, 2.2 * jeans.PX)
    if verbose:
        print(f"  jeans textures {time.time() - t0:.1f}s")
    out = {k: np.zeros((OUT_PX, OUT_PX, 3), np.float32) for k in
           ("mid_f", "mid_a", "near_f", "near_a")}
    out["mid_alpha"] = np.zeros((OUT_PX, OUT_PX), np.float32)
    out["near_alpha"] = np.zeros((OUT_PX, OUT_PX), np.float32)
    out["wall_cover"] = np.zeros((OUT_PX, OUT_PX), np.float32)
    out["depth"] = np.zeros((OUT_PX, OUT_PX), np.float32)

    # porch-light window (render px)
    def win(cx, cy, hw, hh):
        return (max(0, int((cx - hw) * ss)), min(size, int((cx + hw) * ss)),
                max(0, int((cy - hh) * ss)), min(size, int((cy + hh) * ss)))
    fx = cam.project(cam.world(lay.u_fix, lay.v_fix, 0.05)) / ss
    fwin = win(fx[0], fx[1] + 50, 120, 150)

    for y0 in range(0, size, band):
        y1 = min(size, y0 + band)
        X, Y = cam.ray_grid(y0, y1)
        W = wall.shade(lay, X, Y)
        vis = np.ones_like(W["u"])
        m = W["cover"] > 0
        if m.any():
            vis[m] = flash_shadow(lay, J, W["u"][m], W["v"][m])
        mid_f = W["flash"] * vis[..., None]
        mid_a = W["bulb"].copy()
        mid_al = W["cover"].copy()

        # porch light inside its window
        x0, x1, wy0, wy1 = fwin
        r0, r1 = max(y0, wy0), min(y1, wy1)
        if r0 < r1:
            sl = (slice(r0 - y0, r1 - y0), slice(x0, x1))
            Fx = fixtures.fixture(lay, X[sl], Y[sl])
            a = Fx["alpha"][..., None]
            mid_f[sl] = mid_f[sl] * (1 - a) + Fx["flash"]
            mid_a[sl] = mid_a[sl] * (1 - a) + Fx["bulb"] + Fx["emit"]
            mid_al[sl] = mid_al[sl] + (1 - mid_al[sl]) * Fx["alpha"]
        # near layer: jeans, then line, then pins
        uj, vj, zj = cam.hit_plane(X, Y, JEANS_W)
        tx = ((uj - lay.u_jeans) * 1000 + jeans.X0) * jeans.PX
        ty = ((lay.v_pin - vj) * 1000 + jeans.Y0) * jeans.PX
        inside = (tx > -3) & (tx < jeans.TW + 3) & (ty > -3) & (ty < jeans.TH + 3)
        near_f = np.zeros_like(mid_f)
        near_a = np.zeros_like(mid_f)
        near_al = np.zeros(X.shape, np.float32)
        if inside.any():
            idx = np.nonzero(inside)
            a, fl, bl = shade_textured(lay, X, Y, idx, JEANS_W + 0.004, J.alpha, J.albedo, J.normal,
                                       J.height, J.ao, J.metal, sheen=DENIM_SHEEN)
            near_f[idx] = fl * a[..., None]
            near_a[idx] = bl * a[..., None]
            near_al[idx] = a
        Ln = fixtures.line(lay, X, Y)
        la = Ln["alpha"][..., None]
        near_f = near_f * (1 - la) + Ln["flash"] * la
        near_a = near_a * (1 - la) + Ln["bulb"] * la
        near_al = near_al + (1 - near_al) * Ln["alpha"]
        if inside.any():
            a, fl, bl = shade_textured(lay, X, Y, idx, JEANS_W + 0.012, J.pin_alpha, J.pin_albedo,
                                       J.pin_normal, spec_rough=40.0)
            pa = np.zeros(X.shape, np.float32)
            pa[idx] = a
            pf = np.zeros_like(mid_f)
            pb = np.zeros_like(mid_f)
            pf[idx] = fl * a[..., None]
            pb[idx] = bl * a[..., None]
            near_f = near_f * (1 - pa[..., None]) + pf
            near_a = near_a * (1 - pa[..., None]) + pb
            near_al = near_al + (1 - near_al) * pa

        o0, o1 = y0 // ss, y1 // ss
        out["mid_f"][o0:o1] = down(mid_f, ss)
        out["mid_a"][o0:o1] = down(mid_a, ss)
        out["mid_alpha"][o0:o1] = down(mid_al, ss)
        out["near_f"][o0:o1] = down(near_f, ss)
        out["near_a"][o0:o1] = down(near_a, ss)
        out["near_alpha"][o0:o1] = down(near_al, ss)
        out["wall_cover"][o0:o1] = down(W["cover"], ss)
        out["depth"][o0:o1] = down(W["z"], ss)
        if verbose:
            print(f"  rows {y1}/{size}  {time.time() - t0:.1f}s")

    yard, pts, flies = fixtures.night(Camera(OUT_PX), out["mid_alpha"])
    out.update(yard=yard, far=pts, flies=flies)
    out["layout"] = lay
    out["cam_out"] = Camera(OUT_PX)
    return out
