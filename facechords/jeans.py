"""Stage 2 — the subject: a pair of worn selvedge jeans pinned on a line.

Built in the jeans' own plane (millimetres, x right, y DOWN from the line at
the pins). Every region is an anti-aliased skia path rasterised at PX px/mm.
Relief comes from a distance-transform bevel plus explicit drape folds, and
normals are taken from that height field. Wear (whiskers, thigh and knee
fades, roping) is driven partly by hand-placed marks and partly by the
convexity of the relief, so it sits on the ridges the way abrasion does.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import skia
from scipy import ndimage

from .noise import fbm, smoothstep
from .paths import (DIFF, INTERSECT, UNION, ellipse, op, poly, raster, rrect,
                    stroke)

PX = 3.0                      # texture px per mm
X0, Y0 = 300.0, 90.0          # texture origin offset (mm)
TW, TH = int(600 * PX), int(1090 * PX)
PIN_X = 192.0


def tex_matrix() -> skia.Matrix:
    m = skia.Matrix()
    m.setScaleTranslate(PX, PX, X0 * PX, Y0 * PX)
    return m


def R(path):
    return raster(path, TW, TH, tex_matrix())


def cr(pts, n=24):
    """Dense Catmull-Rom samples through pts (open)."""
    P = np.asarray(pts, float)
    P = np.vstack([P[0] * 2 - P[1], P, P[-1] * 2 - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(P[-2])
    return np.array(out)


def top(x):
    """Waistband top edge: pulled up at the pins, sagging between them."""
    x = np.asarray(x, float)
    return -2.0 + 17.0 * (1 - np.clip(np.abs(x) / PIN_X, 0, 1.0) ** 2)


def outline() -> np.ndarray:
    xs = np.linspace(-196, 196, 60)
    runs = [
        cr([(196, -2), (199, 30), (206, 90), (220, 160), (236, 230), (243, 290), (242, 360),
            (236, 520), (230, 690), (222, 860), (215, 988)]),
        cr([(215, 988), (170, 990.5), (120, 989), (70, 984), (25, 977)]),
        cr([(25, 977), (21, 800), (13, 560), (6, 400), (0, 302)]),
        cr([(0, 302), (-6, 400), (-12, 560), (-17, 760), (-20, 878)]),
        np.array([(-20, 878), (-25.5, 884), (-25.5, 933)]),
        cr([(-25.5, 933), (-80, 936.5), (-140, 937.5), (-229, 934)]),
        np.array([(-229, 934), (-229.5, 884), (-224, 878)]),
        cr([(-224, 878), (-222, 690), (-232, 520), (-242, 360), (-244, 290), (-237, 230),
            (-221, 160), (-207, 90), (-200, 30), (-196, -2)]),
        np.stack([xs, top(xs)], 1)[::-1] * np.array([-1, 1]),
    ]
    return np.vstack(runs)


def seg_dist(X, Y, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = np.clip(((X - ax) * dx + (Y - ay) * dy) / L2, 0, 1)
    return np.hypot(X - (ax + t * dx), Y - (ay + t * dy)), t


def polyline_path(pts):
    p = skia.Path()
    p.moveTo(*pts[0])
    for q in pts[1:]:
        p.lineTo(*q)
    return p


@dataclass
class JeansTex:
    alpha: np.ndarray
    albedo: np.ndarray
    normal: np.ndarray
    ao: np.ndarray
    metal: np.ndarray
    height: np.ndarray
    pin_alpha: np.ndarray
    pin_albedo: np.ndarray
    pin_normal: np.ndarray
    shadow_alpha: np.ndarray       # jeans ∪ pins, for the flash shadow


def build(seed: int = 3) -> JeansTex:
    xs = (np.arange(TW, dtype=np.float32) + 0.5) / PX - X0
    ys = (np.arange(TH, dtype=np.float32) + 0.5) / PX - Y0
    X, Y = np.meshgrid(xs, ys)

    sil_path = poly([tuple(p) for p in outline()])
    sil = R(sil_path)
    T = top(X)

    # ---------------------------------------------------------------- regions
    wb_pts = np.linspace(-200, 200, 80)
    wb_path = poly([(x, top(x) - 6) for x in wb_pts] + [(x, top(x) + 40) for x in wb_pts[::-1]])
    waistband = R(op(wb_path, sil_path, INTERSECT))
    loops_x = [-160, -86, 86, 160]
    loops = np.zeros_like(sil)
    loop_paths = []
    for lx in loops_x:
        p = rrect(lx - 5.5, float(top(lx)) - 4, lx + 5.5, float(top(lx)) + 50, 2.0)
        loop_paths.append(p)
        loops = np.maximum(loops, R(p))
    scoop_r = cr([(90, 47), (99, 88), (122, 128), (165, 151), (221, 160)], 16)
    facing_r = poly([tuple(p) for p in scoop_r] + [(208, 90), (203, 47)])
    facing_l = poly([(-x, y) for x, y in scoop_r] + [(-208, 90), (-203, 47)])
    facing = R(op(op(facing_r, facing_l, UNION), sil_path, INTERSECT))
    coin = R(poly([(-191, 47), (-134, 47), (-136, 104), (-189, 106)]))
    fly = R(poly([(2, 47)] + [tuple(p) for p in cr([(40, 47), (40, 170), (33, 196), (2, 212)], 12)]))
    cuff = (X < -20) * smoothstep(882, 886, Y) * sil
    rng = np.random.default_rng(seed + 40)
    ang = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    rad = 1 + 0.10 * np.sin(3 * ang + 1.3) + 0.06 * np.sin(7 * ang) + rng.normal(0, 0.035, ang.size)
    rr = np.radians(-7)
    ex, ey = 37 * rad * np.cos(ang), 15.5 * rad * np.sin(ang)
    rip_path = poly([(128 + ex[i] * np.cos(rr) - ey[i] * np.sin(rr), 655 + ex[i] * np.sin(rr) + ey[i] * np.cos(rr))
                     for i in range(ang.size)])
    rip = R(rip_path)

    # ---------------------------------------------------------------- relief (mm)
    d = ndimage.distance_transform_edt(sil > 0.5).astype(np.float32) / PX
    h = 30.0 * (1 - (1 - np.clip(d / 58.0, 0, 1)) ** 2)

    def ridge(a, b, amp, sig, taper=True):
        dist, t = seg_dist(X, Y, a, b)
        g = np.exp(-(dist / sig) ** 2)
        if taper:
            g *= np.clip(np.sin(np.pi * t), 0, None) ** 0.7
        return amp * g

    folds = [
        ((-186, 14), (-96, 128), 7.5, 11), ((-182, 26), (-142, 196), 5.0, 9),
        ((187, 12), (104, 118), 6.5, 10), ((184, 30), (150, 210), 4.5, 9),
        ((-80, 64), (0, 88), 3.0, 10), ((0, 88), (78, 62), 3.0, 10),
        ((150, 330), (104, 978), 6.0, 22), ((62, 420), (76, 972), 4.5, 15),
        ((206, 700), (186, 962), 3.5, 13), ((-152, 330), (-118, 870), 6.0, 22),
        ((-56, 450), (-82, 872), 4.0, 15), ((-205, 560), (-190, 860), 3.0, 12),
        ((-210, 230), (-120, 300), 3.5, 12), ((212, 236), (128, 296), 3.0, 12),
        ((-120, 40), (-60, 175), 4.0, 9), ((118, 44), (70, 168), 3.6, 9),
        ((30, 220), (-40, 290), 3.0, 10), ((180, 740), (120, 860), 3.2, 10),
        ((210, 820), (150, 930), 2.8, 9), ((-200, 610), (-160, 720), 3.0, 10),
        ((-110, 520), (-150, 640), 2.4, 9), ((-40, 700), (-80, 850), 2.6, 9),
    ]
    for a, b, amp, sig in folds:
        h += ridge(a, b, amp * 1.35, sig * 1.1)
    for side in (-1, 1):
        for j in range(4):
            y0 = 612 + j * 21 + (3 if side < 0 else 0)
            h += ridge((side * 62, y0), (side * 205, y0 + 7), 1.4, 4.5)
        for i in range(6):       # crotch whiskers as tiny ridges
            a = (side * 30, 250 + i * 8)
            b = (side * (148 + i * 12), 212 + i * 21)
            h += ridge(a, b, 0.9, 2.2)
    h += 3.0 * waistband + 3.2 * loops
    h += -1.8 * np.exp(-((Y - (T + 40)) / 1.5) ** 2) * sil           # waistband seam groove
    h += -2.6 * facing + 2.0 * fly + 1.0 * coin
    h += -2.2 * np.exp(-(X - 1.0) ** 2 / 2.0) * (Y > 45) * (Y < 212)  # fly edge
    hem_y = np.interp(X, [25, 70, 120, 170, 215], [977, 984, 989, 990.5, 988]).astype(np.float32)
    h += 2.4 * np.exp(-((Y - hem_y + 9) / 5.0) ** 2) * (X > 20)       # hem roll
    h += 3.5 * cuff + 3.0 * np.exp(-((Y - 885) / 3.0) ** 2) * (X < -20)
    h = h * sil
    h = h * (1 - rip) + (h - 14.0) * rip
    h = ndimage.gaussian_filter(h, 1.0)

    # ---------------------------------------------------------------- fade / wear
    def g2(cx, cy, sx, sy):
        return np.exp(-(((X - cx) / sx) ** 2 + ((Y - cy) / sy) ** 2))

    f = 0.25 + 0.040 * fbm(seed, X / 1.2, Y / 40.0, octaves=3) + 0.030 * fbm(seed + 1, X / 0.6, Y / 2.5, octaves=2)
    f += 0.05 * fbm(seed + 2, X / 30.0, Y / 45.0, octaves=3)
    # each leg wore differently: the right (ripped) knee took the most
    f += 0.30 * g2(-108, 455, 70, 150) + 0.17 * g2(-118, 640, 50, 55)
    f += 0.43 * g2(126, 410, 74, 140) + 0.30 * g2(132, 668, 56, 52)
    f += 0.10 * g2(-122, 150, 82, 70) + 0.15 * g2(124, 160, 78, 66)
    for s in (-1, 1):
        for i in range(6):
            a = (s * (26 + i * 1.5), 248 + i * 9)
            b = (s * (128 + i * 14 + 9 * np.sin(i * 2.1)), 222 + i * 19)
            dist, t = seg_dist(X, Y, a, b)
            amp = 0.24 * (0.6 + 0.4 * np.cos(i * 1.7))
            wob = 1 + 0.6 * smoothstep(-0.5, 1.0, fbm(seed + 30 + i, X / 6.0, Y / 6.0, octaves=2))
            f += amp * np.exp(-(dist / (2.8 * wob)) ** 2) * np.clip(np.sin(np.pi * t), 0, None) ** 2.0
    hs = ndimage.gaussian_filter(h, 1.5 * PX)
    conv = -ndimage.laplace(hs) * PX * PX
    f += np.clip(conv * 0.16, -0.22, 0.36)
    f += 0.20 * np.exp(-d / 4.0)                                      # edge roping
    band = smoothstep(hem_y - 34, hem_y - 2, Y) * (X > 20)
    f += 0.25 * band * (0.5 + 0.5 * np.sin(2 * np.pi * (X / 9.0 + Y / 14.0)))
    f += 0.10 * loops + 0.10 * np.exp(-((Y - T) / 3.0) ** 2)
    f = np.clip(f, 0, 1)

    c0 = np.array([0.014, 0.025, 0.070], np.float32)
    c1 = np.array([0.058, 0.102, 0.212], np.float32)
    c2 = np.array([0.27, 0.35, 0.47], np.float32)
    lo = np.clip(f / 0.5, 0, 1)[..., None]
    hi = np.clip((f - 0.5) / 0.5, 0, 1)[..., None]
    alb = c0 + (c1 - c0) * lo + (c2 - c1) * hi
    alb = alb * (1 - 0.12 * facing[..., None])

    # cuff shows the reverse of the cloth: white weft, faint twill, selvedge ID
    tw = 0.5 + 0.5 * np.sin(2 * np.pi * (X + Y) / 2.6)
    rev = np.array([0.135, 0.165, 0.245], np.float32) * (0.88 + 0.24 * tw[..., None])
    rev = rev * (1 + 0.06 * fbm(seed + 5, X / 1.5, Y / 8.0, octaves=2)[..., None])
    rev = rev * (1 - 0.30 * smoothstep(905, 934, Y)[..., None])
    alb = alb * (1 - cuff[..., None]) + rev * cuff[..., None]
    selv = cuff * smoothstep(-215.5, -214.5, X) * (1 - smoothstep(-206.5, -205.5, X))
    red = selv * np.exp(-((X + 210.5) / 0.9) ** 2)
    alb = alb * (1 - selv[..., None]) + np.array([0.62, 0.60, 0.53], np.float32) * selv[..., None]
    alb = alb * (1 - red[..., None]) + np.array([0.40, 0.035, 0.03], np.float32) * red[..., None]

    # knee blow-out: dark inside, white weft threads bridging, frayed rim
    inside = np.array([0.075, 0.090, 0.130], np.float32)
    alb = alb * (1 - rip[..., None]) + inside * rip[..., None]
    rip_d = ndimage.distance_transform_edt(rip < 0.5).astype(np.float32) / PX
    fray = smoothstep(4.5, 0.5, rip_d) * (1 - rip) * smoothstep(-0.3, 0.6, fbm(seed + 7, X / 0.8, Y / 2.5, octaves=2))
    weft_c = np.array([0.66, 0.65, 0.60], np.float32)
    alb = alb * (1 - fray[..., None]) + weft_c * fray[..., None]
    threads = np.zeros_like(X)
    for k in range(-8, 9):
        yy = 655 + k * 1.75 + 0.7 * np.sin((X - 128) / 8.0 + k * 1.9)
        thick = 0.62 + 0.12 * np.sin(k * 2.3)
        threads = np.maximum(threads, np.clip(1 - np.abs(Y - yy - (X - 128) * np.tan(np.radians(-7))) / thick, 0, 1))
    threads *= rip * (Lattice_mask(seed, X, Y))
    alb = alb * (1 - threads[..., None]) + weft_c * threads[..., None]
    h = h + threads * 13.0

    # ---------------------------------------------------------------- topstitching
    st = skia.Path()
    dash = (2.7, 0.9)
    xs_w = np.linspace(-194, 194, 80)
    for off in (3.5,):
        st.addPath(stroke(polyline_path([(x, top(x) + off) for x in xs_w]), 0.85, dash))
    for off in (36.5, 40.5):
        st.addPath(stroke(polyline_path([(x, top(x) + off) for x in xs_w]), 0.85, dash))
    for off in (0.0, 5.0):
        sp = cr([(34 + off, 47), (34 + off, 168), (28 + off * 0.8, 193), (2, 206 + off * 1.2)], 12)
        st.addPath(stroke(polyline_path(sp), 0.85, dash))
    for s in (-1, 1):
        for off in (3.0, 8.0):
            sp = scoop_r + np.array([off * 0.75, -off * 0.6])
            sp = sp * np.array([s, 1])
            st.addPath(stroke(polyline_path(sp), 0.85, dash))
    for off in (4.0, 9.0):           # flat-felled inseams
        st.addPath(stroke(polyline_path(cr([(25 - off, 977), (21 - off, 800), (12 - off * 0.9, 560), (6 - off * 0.6, 400), (0, 312)])), 0.85, dash))
        st.addPath(stroke(polyline_path(cr([(-20 + off, 878), (-17 + off, 760), (-12 + off * 0.9, 560), (-6 + off * 0.6, 400), (0, 312)])), 0.85, dash))
    st.addPath(stroke(polyline_path(cr([(27, 966), (70, 973), (120, 978), (170, 979.5), (212, 977)])), 0.85, dash))
    for yy in (52.0, 57.0):
        st.addPath(stroke(polyline_path([(-190, yy), (-135, yy)]), 0.85, dash))
    st.addPath(stroke(polyline_path([(-189.5, 57), (-188, 106)]), 0.85, dash))
    st.addPath(stroke(polyline_path([(-136, 57), (-137, 104)]), 0.85, dash))
    for lx in loops_x:
        t0 = float(top(lx))
        st.addPath(stroke(polyline_path([(lx - 3.6, t0 - 1), (lx - 3.6, t0 + 47)]), 0.8, dash))
        st.addPath(stroke(polyline_path([(lx + 3.6, t0 - 1), (lx + 3.6, t0 + 47)]), 0.8, dash))
        for yy in (t0 + 1.5, t0 + 44.5):
            st.addPath(stroke(polyline_path([(lx - 5, yy), (lx + 5, yy)]), 2.2))
    stitch = R(op(st, rip_path, DIFF)) * sil
    thread = np.array([0.40, 0.255, 0.085], np.float32)
    worn = np.clip((f - 0.45) * 1.5, 0, 0.5)[..., None]
    tcol = thread * (1 - worn) + np.array([0.45, 0.40, 0.30], np.float32) * worn
    alb = alb * (1 - stitch[..., None]) + tcol * stitch[..., None]
    h = h + 0.5 * stitch

    # ---------------------------------------------------------------- hardware
    metal = np.zeros_like(X)
    hw = []
    for s in (-1, 1):
        hw += [(s * 92, 50.5, 3.3), (s * 218, 157, 3.3)]
    hw += [(-189, 50.5, 3.0), (-137, 50.5, 3.0)]
    hw_path = skia.Path()
    for cx, cy, r in hw:
        hw_path.addPath(ellipse(cx, cy, r, r))
    hw_path.addPath(ellipse(6, 21, 8.5, 8.5))
    hwm = R(hw_path)
    dd = np.full_like(X, 1e9)
    for cx, cy, r in hw + [(6, 21, 8.5)]:
        dd = np.minimum(dd, np.hypot(X - cx, Y - cy) / r)
    dome = np.sqrt(np.clip(1 - dd ** 2, 0, 1))
    ring = np.exp(-((np.hypot(X - 6, Y - 21) - 6.2) / 0.5) ** 2) * hwm
    h = h + hwm * (2.0 + 2.5 * dome) - 0.8 * ring
    copper = np.array([0.36, 0.22, 0.11], np.float32) * (1 - 0.35 * ring[..., None])
    alb = alb * (1 - hwm[..., None]) + copper * hwm[..., None]
    metal = hwm

    h = h * np.maximum(sil, hwm)
    gy, gx = np.gradient(h, 1.0 / PX)
    N = np.stack([-gx, gy, np.ones_like(h)], -1)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    ao = np.clip(1 - 0.048 * (ndimage.gaussian_filter(h, 9 * PX) - h), 0.40, 1.0)
    ao = ao * np.clip(1 - 0.06 * np.maximum(ndimage.gaussian_filter(h, 2.5 * PX) - h, 0), 0.5, 1.0)
    ao = ao * (1 - 0.40 * rip * (1 - threads))
    # the gap at the crotch and between the legs is in deep fold shadow
    ao = ao * (1 - 0.35 * np.exp(-np.maximum(0, d - 0) / 6.0) * (np.abs(X) < 30) * (Y > 290))

    # ---------------------------------------------------------------- clothespins
    pin_a = np.zeros_like(X)
    pin_alb = np.zeros(X.shape + (3,), np.float32)
    pin_h = np.zeros_like(X)
    wood = np.array([0.50, 0.37, 0.22], np.float32)
    for px_, tilt, shade_k in ((-PIN_X, 5.0, 0.95), (PIN_X, -7.0, 1.0)):
        p = rrect(px_ - 5.6, -50, px_ + 5.6, 27, 3.0)
        notch = ellipse(px_ - 5.6, 6, 2.0, 3.2)
        notch.addPath(ellipse(px_ + 5.6, 6, 2.0, 3.2))
        p = op(p, notch, DIFF)
        m = skia.Matrix()
        m.setRotate(tilt, px_, 0)
        p.transform(m)
        a = R(p)
        dpin = ndimage.distance_transform_edt(a > 0.5).astype(np.float32) / PX
        c, s_ = np.cos(np.radians(-tilt)), np.sin(np.radians(-tilt))
        ly = (X - px_) * s_ + Y * c
        lx = (X - px_) * c - Y * s_
        grain = fbm(seed + 20 + int(px_ > 0), lx / 0.5, ly / 25.0, octaves=3)
        col = wood * shade_k * (1 + 0.10 * grain[..., None])
        # spring: a steel band across the pin and the coil on its side
        spring = (np.abs(ly + 12) < 1.6) * (np.abs(lx) < 5.8)
        coil = np.exp(-((np.hypot(lx - 5.2, ly + 12) - 3.2) / 0.8) ** 2)
        steel = np.clip(spring + coil, 0, 1).astype(np.float32)
        col = col * (1 - steel[..., None]) + np.array([0.22, 0.22, 0.23], np.float32) * steel[..., None]
        a = np.maximum(a, coil * (np.hypot(lx - 5.2, ly + 12) < 4.6))
        hh = 6.0 * np.sqrt(np.clip(dpin / 5.6 * (2 - dpin / 5.6), 0, 1)) + 1.2 * steel
        pin_a = np.maximum(pin_a, a)
        pin_alb = pin_alb * (1 - a[..., None]) + col * a[..., None]
        pin_h = np.maximum(pin_h, hh * a)
    pin_h = ndimage.gaussian_filter(pin_h, 0.8)
    gy, gx = np.gradient(pin_h, 1.0 / PX)
    PN = np.stack([-gx, gy, np.ones_like(pin_h)], -1)
    PN /= np.linalg.norm(PN, axis=-1, keepdims=True)

    alpha = np.maximum(sil, hwm * sil)
    return JeansTex(alpha=alpha, albedo=alb.astype(np.float32), normal=N.astype(np.float32),
                    ao=ao.astype(np.float32), metal=metal.astype(np.float32), height=h.astype(np.float32),
                    pin_alpha=pin_a, pin_albedo=pin_alb, pin_normal=PN.astype(np.float32),
                    shadow_alpha=np.maximum(alpha, pin_a))


def Lattice_mask(seed, X, Y):
    """A few weft threads in the blow-out have snapped."""
    n = fbm(seed + 9, X / 6.0, Y / 1.2, octaves=2)
    return smoothstep(-0.9, -0.5, n)
