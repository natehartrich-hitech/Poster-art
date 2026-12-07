"""Stage 2 — the clapboard wall and corner board, ray-cast in wall space.

Every texture lives in metric wall coordinates. Edges are box-filtered
against the pixel footprint so nothing aliases at the grazing left end.
Returns linear-light radiance split by light source, so the optics stage can
blur the ambient (bulb) exposure with hand shake and keep the flash frozen.
"""
from __future__ import annotations

import numpy as np

from .layout import (BOARD_PHASE, EXPOSURE, TRIM_D, TRIM_W, W_BUTT, W_TOP, Layout)
from .noise import Lattice, fbm, smoothstep

PAINT = np.array([0.62, 0.585, 0.490], np.float32)     # old cream latex, linear
PAINT_TRIM = np.array([0.665, 0.640, 0.555], np.float32)
WOOD = np.array([0.300, 0.275, 0.240], np.float32)       # silvered cedar
RUST = np.array([0.30, 0.13, 0.05], np.float32)
GRIME = np.array([0.28, 0.27, 0.19], np.float32)

FLASH_POWER = 1.75      # radiance scale for the flash (linear units)
BULB_POWER = 0.110      # 60 W incandescent, close to the wall
BULB_RGB = np.array([1.0, 0.58, 0.25], np.float32)   # 2700 K on daylight film
FLASH_RGB = np.array([1.0, 0.97, 0.93], np.float32)


def boxstep(x, edge, fp):
    """Coverage of the half-line x > edge over a pixel of footprint fp."""
    return np.clip((x - edge) / np.maximum(fp, 1e-6) + 0.5, 0.0, 1.0)


def lap_shadow(v_s, w_s, v_edge, Lv, Lw, soft):
    """Point (v_s, w_s) under a horizontal edge at (v_edge, W_BUTT); light at (Lv, Lw).
    Returns visibility 0..1 (soft penumbra)."""
    above = Lv > v_edge + 1e-4
    t = (v_edge - v_s) / np.maximum(Lv - v_s, 1e-4)
    w_at = w_s + t * (Lw - w_s)
    pen = np.maximum(soft * t, 4e-4)
    vis = smoothstep(-pen, pen, w_at - W_BUTT)
    return np.where(above, vis, 1.0).astype(np.float32)


def shade(lay: Layout, X, Y):
    cam = lay.cam
    u, v, z = cam.hit_plane(X, Y, 0.0)
    t, n = cam.t, cam.n
    d_t = X * t[0] + t[2]
    d_n = X * n[0] + n[2]
    tan_b = d_t / -d_n
    tan_a = Y / -d_n
    fp_u = np.abs(np.gradient(u, axis=1)) + 1e-7
    fp_v = np.abs(np.gradient(v, axis=0)) + 1e-7
    H, W = u.shape

    uc = lay.u_corner
    u_side = uc + TRIM_W
    # ---- regions (with parallax for the proud corner board)
    shift = TRIM_D * np.abs(tan_b)
    cov_any = boxstep(u, uc - shift, fp_u)                     # anything but night
    cov_wall = boxstep(u, u_side, fp_u)                        # clapboards
    cov_side = boxstep(u, u_side - shift, fp_u) - cov_wall     # corner-board return face
    cov_trim = np.clip(cov_any - cov_wall - cov_side, 0, 1)

    # ---- clapboard profile
    w_mid = 0.5 * (W_BUTT + W_TOP)
    v_s = v - w_mid * tan_a
    q = (v_s - BOARD_PHASE) / EXPOSURE
    k = np.floor(q)
    phi = q - k
    fp_phi = fp_v / EXPOSURE
    w_s = W_TOP + (W_BUTT - W_TOP) * (1 - phi)
    b = np.clip((W_BUTT - W_TOP) * tan_a / EXPOSURE, 0, 0.2)      # butt face band (looking up)
    butt = boxstep(phi, 1 - b, fp_phi) * (b > 0)
    # AA the sawtooth discontinuity at phi = 0/1 for the face itself
    slope = (W_BUTT - W_TOP) / EXPOSURE
    Nface = np.array([0.0, slope, 1.0]) / np.sqrt(1 + slope * slope)

    # per-board variation
    rng = np.random.default_rng(7)
    board_tint = rng.normal(0, 0.025, 400).astype(np.float32)
    joint_u = rng.uniform(uc + 0.25, uc + 2.6, 400).astype(np.float32)
    has_joint = rng.random(400) < 0.55
    ki = (k.astype(np.int64) % 400)

    # ---- micro texture
    grain = fbm(11, u * 6.0, v * 160.0, octaves=4)                 # along u
    chipn = fbm(12, u * 15.0, v * 34.0, octaves=6, gain=0.62)
    chipn += 0.22 * fbm(22, u * 90.0, v * 260.0, octaves=2)           # ragged, grain-led edges
    chipn += 0.60 * smoothstep(0.26, 0.0, phi) - 0.10                # butt edges weather first
    chipn += 0.45 * smoothstep(0.30, 0.0, (u - u_side))             # and board ends at the trim
    chipn += 0.25 * smoothstep(0.2, -0.8, v)                         # splash zone low on the wall
    painted = 1 - smoothstep(1.50, 1.58, chipn)                       # 1 = paint intact
    lip = smoothstep(1.33, 1.50, chipn) * painted                     # lifted, dirty paint edge
    crackn = fbm(13, u * 9.0, v * 120.0, octaves=3)
    crack = smoothstep(0.035, 0.0, np.abs(crackn)) * painted * smoothstep(0.2, 0.9, fbm(23, u * 3, v * 3, octaves=2))
    grime = smoothstep(-0.2, 1.2, fbm(14, u * 2.0, v * 3.0, octaves=3)) * 0.35
    grime = grime + 0.30 * smoothstep(0.10, 0.0, phi)               # dirt held under the laps
    brush = fbm(15, u * 30.0, v * 300.0, octaves=2) * 0.018

    alb = PAINT[None, None, :] * (1 + board_tint[ki][..., None] + brush[..., None])
    alb = alb * (1 - 0.14 * crack[..., None])
    alb = alb * (1 - grime[..., None] * 0.25) + GRIME * grime[..., None] * 0.03
    wood = WOOD * (1 + 0.28 * grain[..., None])
    alb = alb * (1 - 0.12 * lip[..., None])
    alb = alb * painted[..., None] + wood * (1 - painted[..., None])

    # butt joints between board lengths
    ju = joint_u[ki]
    joint = has_joint[ki] * np.clip(1 - np.abs(u - ju) / (0.0016 + fp_u), 0, 1)
    alb *= (1 - 0.75 * joint)[..., None]

    # nails at 16" studs, ~22 mm above each butt, with rust tears below
    stud0 = uc + TRIM_W + 0.11
    si = np.round((u - stud0) / 0.406)
    jit = Lattice(24)(si * 7.3, k * 5.1)
    us = stud0 + si * 0.406 + 0.012 * jit
    dn = np.hypot((u - us) / 1.0, (phi - 0.21 - 0.03 * jit) * EXPOSURE)
    present = Lattice(25)(si * 3.7, k * 2.9) > -0.6
    nail = np.clip(1 - (dn - 0.0030) / (fp_u + 1e-4), 0, 1) * present * 0.55
    run = (phi < 0.21) & (phi > 0.0)
    tear = np.exp(-((u - us) / 0.0035) ** 2) * run * smoothstep(0.0, 0.2, phi) * 0.8
    tear *= (Lattice(16)(us * 37.0, k * 3.1) > -0.3)
    alb = alb * (1 - tear[..., None] * 0.55) + RUST * tear[..., None] * 0.35
    alb = alb * (1 - nail[..., None]) + np.array([0.16, 0.11, 0.08], np.float32) * nail[..., None]

    # crevice occlusion right under each butt edge
    crev = 0.62 + 0.38 * smoothstep(-1.0, 1.0, fbm(26, u * 14.0, k * 1.7, octaves=3))
    ao = 1 - 0.38 * crev * np.exp(-((1 - phi) * EXPOSURE) / (0.0011 + 0.0009 * crev))
    ao = ao * (1 - 0.16 * np.exp(-(phi * EXPOSURE) / 0.0025) * (tan_a < 0))

    # ---- normals in wall-local frame
    bump_u = fbm(17, u * 40.0, v * 400.0, octaves=2) * 0.04
    Nl = np.empty((H, W, 3), np.float32)
    Nl[..., 0] = bump_u
    Nl[..., 1] = Nface[1]
    Nl[..., 2] = Nface[2]
    bm = butt[..., None]
    Nl = Nl * (1 - bm) + np.array([0, -1.0, 0.25], np.float32) * bm
    alb = alb * (1 - 0.25 * butt[..., None])

    # ---- lighting (wall-local positions)
    def local(P):
        P = np.asarray(P, float) - cam.W0
        return np.array([P @ cam.t, P[1], P @ cam.n])
    Fl = local(cam.F)
    Bl = lay.bulb

    Ws = np.where(butt > 0.5, W_BUTT - 0.5 * (W_BUTT - W_TOP), w_s)
    v_edge = (k + 1) * EXPOSURE + BOARD_PHASE

    def light(L, power, soft):
        Lu, Lv, Lw = L
        du, dv, dw = Lu - u, Lv - v_s, Lw - Ws
        r2 = du * du + dv * dv + dw * dw
        r = np.sqrt(r2)
        ndl = (Nl[..., 0] * du + Nl[..., 1] * dv + Nl[..., 2] * dw) / r
        vis = lap_shadow(v_s, Ws, v_edge, Lv, Lw, soft) * (1 - butt) + butt
        return np.clip(ndl, 0, None) * vis / r2 * power, r

    E_f, rf = light(Fl, FLASH_POWER, 0.012)
    # compact-flash beam: about one stop down at the frame corners
    Pw = cam.world(u, v_s, Ws)
    D = Pw - cam.F
    cosang = D[..., 2] / np.linalg.norm(D, axis=-1)
    E_f *= cosang ** 8

    E_b, rb = light(Bl, BULB_POWER, 0.03)
    E_b *= scallop(lay, u, v_s, Ws)

    rad_flash = alb * (E_f * ao)[..., None] * FLASH_RGB
    rad_bulb = alb * (E_b * ao)[..., None] * BULB_RGB

    # ---- corner board (front + return face)
    tgrain = fbm(18, u * 120.0, v * 4.0, octaves=3)
    talb = PAINT_TRIM * (1 + 0.03 * tgrain[..., None])
    tchip = smoothstep(0.55, 0.62, fbm(19, u * 30.0, v * 6.0, octaves=4))
    talb = talb * (1 - tchip[..., None]) + WOOD * tchip[..., None]
    # front face
    uf = u + TRIM_D * np.abs(tan_b)
    trim_f, _ = point_light(cam, lay, uf, v, TRIM_D, np.array([0, 0, 1.0]), Fl, FLASH_POWER)
    trim_b, _ = point_light(cam, lay, uf, v, TRIM_D, np.array([0, 0, 1.0]), Bl, BULB_POWER)
    trim_b *= scallop(lay, uf, v, TRIM_D)
    # return face, normal +u
    ws = np.clip((u_side - u) / np.maximum(np.abs(tan_b), 1e-3), 0, TRIM_D)
    side_f, _ = point_light(cam, lay, np.full_like(u, u_side), v + ws * tan_a, ws,
                            np.array([1.0, 0, 0]), Fl, FLASH_POWER)
    side_b, _ = point_light(cam, lay, np.full_like(u, u_side), v + ws * tan_a, ws,
                            np.array([1.0, 0, 0]), Bl, BULB_POWER)
    side_b *= scallop(lay, np.full_like(u, u_side), v, ws)
    beam = cosang[..., None] ** 8
    tr_flash = talb * (trim_f[..., None] * cov_trim[..., None] + side_f[..., None] * cov_side[..., None] * 0.9) * FLASH_RGB * beam
    tr_bulb = talb * (trim_b[..., None] * cov_trim[..., None] + side_b[..., None] * cov_side[..., None]) * BULB_RGB

    cw = cov_wall[..., None]
    flash = rad_flash * cw + tr_flash
    bulb = rad_bulb * cw + tr_bulb
    return dict(flash=flash.astype(np.float32), bulb=bulb.astype(np.float32),
                cover=cov_any.astype(np.float32), u=u, v=v, z=z)


def point_light(cam, lay, u, v, w, N, L, power):
    du, dv, dw = L[0] - u, L[1] - v, L[2] - w
    r2 = du * du + dv * dv + dw * dw
    r = np.sqrt(r2)
    ndl = (N[0] * du + N[1] * dv + N[2] * dw) / r
    return np.clip(ndl, 0, None) / r2 * power, r


def scallop(lay: Layout, u, v, w):
    """The fixture's cast base (a disc above the bulb, against the wall) blocks
    upward light, throwing the classic parabolic scallop on the siding."""
    Bu, Bv, Bw = lay.bulb
    v_disc = Bv + 0.050
    R, wc = 0.050, 0.050
    up = v > v_disc + 1e-3
    s = (v_disc - Bv) / np.maximum(v - Bv, 1e-3)
    pu = Bu + s * (u - Bu)
    pw = Bw + s * (w - Bw)
    d = np.hypot(pu - Bu, pw - wc) - R
    vis = smoothstep(-0.012, 0.014, d)
    return np.where(up, vis, 1.0).astype(np.float32)
