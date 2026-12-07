"""Stage 2 subjects as skia paths in plane-local metres.

Every part lives on a vertical ``Plane``: the same path is projected onto the
screen (homography) and onto the sand along the sun's rays (affine). So the
cast shadow is the silhouette, stretched exactly as the low sun would.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import skia

from .geom import Plane

RNG_SEED = 1976


# ----------------------------------------------------------- helpers ----
def poly(pts, close=True) -> skia.Path:
    p = skia.Path()
    pts = np.asarray(pts, float)
    p.moveTo(*pts[0])
    for q in pts[1:]:
        p.lineTo(*q)
    if close:
        p.close()
    return p


def circle(c, r) -> skia.Path:
    p = skia.Path()
    p.addCircle(float(c[0]), float(c[1]), float(r))
    return p


def catmull(pts, n=80):
    """Centripetal-ish Catmull-Rom through ``pts`` (k x 2) -> n points."""
    P = np.asarray(pts, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    seg = len(P) - 3
    out = []
    for i in range(seg):
        p0, p1, p2, p3 = P[i:i + 4]
        m = max(2, n // seg)
        t = np.linspace(0, 1, m, endpoint=(i == seg - 1))[:, None]
        t2, t3 = t * t, t * t * t
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.vstack(out)


def ribbon(pts, widths, n=90, caps=True) -> list[skia.Path]:
    """A smooth limb / strand: spline through ``pts`` with interpolated width."""
    C = catmull(pts, n)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    s = seg / seg[-1]
    wk = np.interp(s, np.linspace(0, 1, len(widths)), widths)
    T = np.gradient(C, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    N = np.stack([-T[:, 1], T[:, 0]], 1)
    L = C + N * wk[:, None] / 2
    R = C - N * wk[:, None] / 2
    out = [poly(np.vstack([L, R[::-1]]))]
    if caps:
        out += [circle(C[0], wk[0] / 2), circle(C[-1], wk[-1] / 2)]
    return out


def lens(c, half_w, half_t, tilt_deg, bulge=0.0, n=90) -> skia.Path:
    """Thin lens / brim shape centred on ``c``."""
    x = np.linspace(-1, 1, n)
    top = half_t * (1 - x ** 2) ** 0.6 + bulge * (1 - x ** 2)
    bot = -half_t * (1 - x ** 2) ** 0.6 + bulge * (1 - x ** 2)
    pts = np.vstack([np.stack([x * half_w, top], 1), np.stack([x[::-1] * half_w, bot[::-1]], 1)])
    a = np.radians(tilt_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return poly(pts @ R.T + np.asarray(c))


@dataclass
class Group:
    plane: Plane
    parts: dict[str, list[skia.Path]] = field(default_factory=dict)

    def add(self, key, paths):
        if isinstance(paths, skia.Path):
            paths = [paths]
        self.parts.setdefault(key, []).extend(paths)

    def all(self, keys=None):
        for k, v in self.parts.items():
            if keys is None or k in keys:
                yield from v


# ------------------------------------------------------- palm trunk ----
TRUNK_PLANE = Plane(o=(2.66, 9.35), u=(1.0, 0.0))
CROWN_H = 6.05


def trunk_x(h):
    return -0.30 * h + 0.0078 * h * h


def trunk_r(h):
    return 0.150 + 0.085 * np.exp(-h / 0.30) + 0.012 * np.exp(-((h - 3.2) / 2.0) ** 2)


def trunk_ring(h):
    """Leaf-scar rings: narrow ridges every 6-11 cm, irregular in pitch and
    strength (the trunk grew faster in some years)."""
    ph = h / 0.084 + 0.9 * np.sin(h * 1.7) + 0.45 * np.sin(h * 4.3 + 1.0) + 0.2 * np.sin(h * 11.0)
    amp = 0.55 + 0.45 * np.sin(np.floor(ph) * 2.39) ** 2
    return amp * np.abs(np.sin(np.pi * ph)) ** 10


def build_trunk() -> Group:
    g = Group(TRUNK_PLANE)
    h = np.linspace(-0.40, CROWN_H + 0.15, 2600)
    xc = trunk_x(h)
    r = trunk_r(h) * (1 + 0.024 * trunk_ring(h))
    # outline normal to the leaning centreline
    dx = np.gradient(xc, h)
    n = np.stack([1 / np.sqrt(1 + dx * dx), -dx / np.sqrt(1 + dx * dx)], 1)
    C = np.stack([xc, h], 1)
    rng = np.random.default_rng(RNG_SEED + 1)
    jitter = 1 + 0.010 * np.convolve(rng.standard_normal(len(h)), np.ones(9) / 9, "same")
    L = C - n * (r * jitter)[:, None]
    R = C + n * (r * jitter[::-1])[:, None]
    # cut level with the sand (not square to the leaning axis)
    def clip(side):
        keep = side[:, 1] >= 0
        i = np.argmax(keep)
        a, b = side[i - 1], side[i]
        t = (0 - a[1]) / (b[1] - a[1])
        return np.vstack([a + t * (b - a), side[keep]])
    body = poly(np.vstack([clip(L), clip(R)[::-1]]))
    g.add("trunk", body)
    x0 = trunk_x(0.0)
    for (dxr, w, hgt) in ((-0.21, 0.11, 0.045), (0.20, 0.12, 0.040)):
        xx = np.linspace(-1, 1, 40)
        hump = np.stack([x0 + dxr + xx * w, hgt * (1 - xx ** 2) ** 0.7], 1)
        g.add("trunk", poly(np.vstack([[x0 + dxr - w, -0.02], hump, [x0 + dxr + w, -0.02]])))
    return g


def build_crown() -> Group:
    """Coconut fronds hanging into the top of the frame (cut-out silhouettes)."""
    g = Group(TRUNK_PLANE)
    rng = np.random.default_rng(RNG_SEED + 2)
    cx = trunk_x(CROWN_H)
    cpt = np.array([cx, CROWN_H])
    g.add("crown", circle(cpt, 0.30))
    # coconuts
    for k in range(5):
        a = np.radians(200 + 28 * k + rng.uniform(-8, 8))
        g.add("crown", circle(cpt + 0.30 * np.array([np.cos(a), np.sin(a)]) + [0, -0.05], 0.095))
    # (start angle deg, length m, droop rad, leaflet length m)
    fronds = [(150, 2.25, 2.35, 0.72), (190, 2.8, 1.15, 0.68), (130, 2.1, 2.5, 0.66),
              (212, 2.5, 0.85, 0.60), (232, 2.6, 0.55, 0.55), (126, 2.8, 2.0, 0.70),
              (20, 3.6, -1.60, 0.76), (45, 3.3, -1.75, 0.72), (-8, 3.2, -1.25, 0.70),
              (262, 2.2, 0.25, 0.50), (100, 3.0, 2.35, 0.66)]
    for (a0, L, droop, lf) in fronds:
        a0 = np.radians(a0 + rng.uniform(-4, 4))
        p = np.linspace(0, 1, 160)
        ang = a0 + droop * p ** 1.6
        step = L / (len(p) - 1)
        pts = cpt + np.cumsum(np.stack([np.cos(ang), np.sin(ang)], 1) * step, 0)
        pts = np.vstack([cpt, pts[:-1]])
        g.add("frond", ribbon(pts[::8], [0.075, 0.055, 0.024], n=120))
        # leaflets: two ranks hanging below the rachis; a few torn out
        nleaf = int(L / 0.040)
        for i in range(nleaf):
            q = 0.08 + 0.92 * i / nleaf
            j = int(q * (len(pts) - 1))
            base = pts[j]
            ta = ang[j]
            for side in (-1, 1):
                if rng.uniform() < 0.05:
                    continue
                ll = 1.22 * lf * (1 - 0.62 * q ** 1.7) * rng.uniform(0.82, 1.08)
                hang = -np.pi / 2 + side * rng.uniform(0.22, 0.55)
                perp = ta - side * np.pi / 2
                d = 0.42 * np.array([np.cos(perp), np.sin(perp)]) + 0.58 * np.array([np.cos(hang), np.sin(hang)])
                d /= np.linalg.norm(d)
                bend = np.array([d[1], -d[0]]) * side * 0.10 * ll
                root = base - d * 0.012                       # tucked under the rachis
                mid = base + d * ll * 0.45 + bend * 0.5 + np.array([0, -0.04 * ll])
                tip = base + d * ll * 0.92 + np.array([0, -0.28 * ll]) + bend
                w = 0.032 * rng.uniform(0.8, 1.15)
                g.add("leaf", ribbon([root, mid, tip], [w * 0.95, w, w * 0.12], n=26, caps=False))
    return g


# ---------------------------------------------------------- hammock ----
LEFT_ANCHOR = (-4.90, 10.30, 1.76)          # palm off frame left: x, z, h


def _hammock_plane():
    bx = 2.66 + trunk_x(1.62) - trunk_r(1.62) * 0.9
    bz = 9.35
    ax, az, _ = LEFT_ANCHOR
    d = np.array([bx - ax, bz - az])
    L = np.linalg.norm(d)
    return Plane(o=(ax, az), u=tuple(d / L)), L


HAM_PLANE, ANCHOR_SPAN = _hammock_plane()
E1 = 3.02                     # fabric ends (s along the plane)
BED = 2.78
E2 = E1 + BED
RING1 = (E1 - 0.52, 1.39)
RING2 = (E2 + 0.55, 1.37)


def rim(s):
    """Height of the fabric's near edge at plane coordinate s."""
    t = np.clip((s - E1) / BED, 0, 1)
    return 1.155 + (1.13 - 1.155) * t - 0.40 * (4 * t * (1 - t)) ** 0.92


def belly(s):
    t = np.clip((s - E1) / BED, 0, 1)
    return rim(s) - 0.255 * np.sin(np.pi * t) ** 0.72


def _rel(sr, dh):
    """Point at bed-relative coordinate sr (m from E1), dh above the rim."""
    s = E1 + sr
    return np.array([s, rim(s) + dh])


def build_hammock() -> Group:
    g = Group(HAM_PLANE)
    rng = np.random.default_rng(RNG_SEED + 3)
    s = np.linspace(E1, E2, 400)
    top = np.stack([s, rim(s)], 1)
    bot = np.stack([s, belly(s)], 1)
    g.add("fabric", poly(np.vstack([top, bot[::-1]])))

    # --- end strings, rings and ropes --------------------------------
    for (ring, e, sgn) in ((RING1, E1, 1), (RING2, E2, -1)):
        ring = np.array(ring)
        g.add("rope", circle(ring, 0.034))
        for k in range(9):
            f = k / 8
            se = e + sgn * (0.02 + 0.26 * f)
            target = np.array([se, rim(se) - (belly(se) * 0 + (rim(se) - belly(se)) * (0.15 + 0.7 * f))])
            mid = 0.5 * (ring + target) + [0, -0.012]
            g.add("rope", ribbon([ring, mid, target], [0.0085, 0.0075, 0.0085], n=16))
    ax = 0.0
    ah = LEFT_ANCHOR[2]
    r1 = np.array(RING1)
    xs = np.linspace(ax - 0.4, r1[0], 30)
    hs = np.interp(xs, [ax, r1[0]], [ah, r1[1]]) - 0.05 * np.sin(np.pi * np.clip((xs - ax) / (r1[0] - ax), 0, 1))
    pts = np.stack([xs, hs], 1)
    g.add("rope", ribbon(np.vstack([pts[:-1:3], pts[-1:]]), [0.018, 0.017], n=60))
    r2 = np.array(RING2)
    bx, bh = ANCHOR_SPAN, 1.62
    xs = np.linspace(r2[0], bx + 0.05, 12)
    hs = np.interp(xs, [r2[0], bx], [r2[1], bh]) - 0.025 * np.sin(np.pi * np.clip((xs - r2[0]) / (bx - r2[0]), 0, 1))
    g.add("rope", ribbon(np.stack([xs, hs], 1), [0.018, 0.017], n=40))
    # three turns of rope around the trunk (in the hammock plane, which
    # passes through the trunk's sun-side face)
    tx = ANCHOR_SPAN + trunk_r(1.62) * 0.9
    for j, dh in enumerate((-0.035, 0.0, 0.034)):
        y0 = bh + dh
        pts = [[tx - trunk_r(y0) * 1.07, y0 + 0.010], [tx, y0 - 0.006 + 0.004 * j], [tx + trunk_r(y0) * 1.07, y0 + 0.012]]
        g.add("rope", ribbon(pts, [0.019, 0.020, 0.019], n=20))

    # --- fringe: a band of diamond netting, then thread tassels ------
    pitch = 0.046
    sfs = np.arange(E1 + 0.10, E2 - 0.08, pitch)
    sfs = sfs + rng.uniform(-0.004, 0.004, len(sfs))
    depth = 0.048
    top = [np.array([sf, belly(sf) + 0.004]) for sf in sfs]
    mid = [np.array([0.5 * (sfs[i] + sfs[i + 1]), belly(0.5 * (sfs[i] + sfs[i + 1])) - depth * rng.uniform(0.9, 1.1)])
           for i in range(len(sfs) - 1)]
    for i, m in enumerate(mid):
        for p in (top[i], top[i + 1]):
            g.add("fringe", ribbon([p, 0.5 * (p + m) + [0, -0.004], m], [0.0062, 0.0055, 0.0062], n=10, caps=False))
        g.add("fringe", circle(m, 0.0075))                     # knot
        ln = rng.uniform(0.060, 0.105)
        sway = rng.uniform(-0.012, 0.012)
        for f in (-1, 0, 1):
            tip = m + [sway + f * 0.007, -ln * rng.uniform(0.85, 1.0)]
            g.add("fringe", ribbon([m, 0.5 * (m + tip) + [sway * 0.4 + f * 0.002, 0], tip],
                                   [0.0045, 0.0040, 0.0022], n=10, caps=False))
    # selvedge cord along the belly
    sb = np.linspace(E1 + 0.06, E2 - 0.06, 120)
    g.add("fringe", ribbon(np.stack([sb, belly(sb) + 0.002], 1)[::6], [0.010, 0.010], n=200))
    return g


def build_sleeper() -> Group:
    """Person in the hammock: hat over the face, one knee up, arm trailing."""
    g = Group(HAM_PLANE)
    # torso: top contour above the rim, bottom tucked into the pocket
    sr = np.linspace(0.40, 1.42, 80)
    lift = (0.09 + 0.075 * np.exp(-((sr - 0.78) / 0.20) ** 2)
            + 0.03 * np.exp(-((sr - 1.12) / 0.14) ** 2)
            - 0.04 * np.clip((sr - 1.30) / 0.12, 0, 1))
    lift *= np.clip((sr - 0.40) / 0.10, 0, 1) ** 0.5 * 0.85 + 0.15
    topc = np.stack([E1 + sr, rim(E1 + sr) + lift], 1)
    botc = np.stack([E1 + sr[::-1], rim(E1 + sr[::-1]) - 0.15], 1)
    g.add("body", poly(np.vstack([topc, botc])))
    # head (mostly under the hat) and neck
    hc = _rel(0.30, 0.030)
    hd = skia.Path()
    hd.addOval(skia.Rect(hc[0] - 0.112, hc[1] - 0.098, hc[0] + 0.112, hc[1] + 0.098))
    g.add("body", hd)
    g.add("body", ribbon([_rel(0.30, 0.02), _rel(0.46, 0.07)], [0.11, 0.12], n=10))
    # hat over the face: crown + brim, tilted a little towards the feet
    g.add("hat", lens(_rel(0.31, 0.098), 0.240, 0.015, -8.0, bulge=0.014))
    crown = np.array([[-0.105, 0.0], [-0.098, 0.075], [-0.07, 0.105], [-0.02, 0.092],
                      [0.025, 0.108], [0.075, 0.100], [0.100, 0.070], [0.107, 0.0]])
    a = np.radians(-8.0)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    g.add("hat", poly(catmull(np.vstack([crown, crown[:1]]), 60) @ R.T + _rel(0.32, 0.104)))
    # legs: left knee up, right leg long with the foot over the end
    hip = _rel(1.33, 0.02)
    knee = _rel(1.80, 0.40)
    ankle = _rel(2.12, 0.04)
    g.add("body", ribbon([hip, 0.5 * (hip + knee) + [0, 0.012], knee], [0.16, 0.14, 0.11], n=30))
    g.add("body", ribbon([knee, 0.5 * (knee + ankle) + [0.01, 0.0], ankle], [0.105, 0.095, 0.072], n=30))
    hip2 = _rel(1.30, -0.01)
    ank2 = _rel(2.47, 0.10)
    g.add("body", ribbon([hip2, _rel(1.85, 0.06), _rel(2.20, 0.075), ank2], [0.15, 0.115, 0.09, 0.072], n=40))
    # bare foot, toes up: heel, sole, toe tip, instep
    heel = ank2 + [0.035, -0.035]
    foot = np.array([heel + [-0.02, 0.00], heel + [0.028, -0.010], heel + [0.050, 0.030],
                     heel + [0.060, 0.110], heel + [0.066, 0.175], heel + [0.068, 0.205],
                     heel + [0.058, 0.226], heel + [0.044, 0.222], heel + [0.034, 0.229],
                     heel + [0.020, 0.214], heel + [0.008, 0.190], heel + [-0.012, 0.150],
                     heel + [-0.040, 0.110], heel + [-0.060, 0.085]])
    g.add("body", poly(catmull(np.vstack([foot, foot[:1]]), 70)))
    # the trailing arm: shoulder over the rim, fingertips just above the sand
    sh = _rel(0.62, 0.075)
    el = _rel(0.70, -0.27)
    wr = _rel(0.775, -0.52)
    g.add("arm", ribbon([sh, _rel(0.665, -0.10), el], [0.10, 0.085, 0.076], n=30))
    g.add("arm", ribbon([el, _rel(0.74, -0.40), wr], [0.074, 0.064, 0.052], n=30))
    # relaxed hand seen edge-on: palm, curled fingers, thumb a little apart
    W = wr
    hand = np.array([[-0.026, 0.0], [-0.034, -0.040], [-0.036, -0.085], [-0.030, -0.125],
                     [-0.018, -0.158], [0.000, -0.176], [0.016, -0.172], [0.026, -0.150],
                     [0.022, -0.120], [0.030, -0.090], [0.030, -0.050], [0.026, 0.0]])
    a = np.radians(10.0)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    g.add("arm", poly(catmull(np.vstack([hand, hand[:1]]) @ R.T + W, 90)))
    thumb = [W + [0.020, -0.030], W + [0.042, -0.070], W + [0.040, -0.098]]
    g.add("arm", ribbon(thumb, [0.024, 0.020, 0.014], n=14))
    # finger separations: two hairline gaps near the tips are drawn as cuts
    g.add("finger_gap", ribbon([W + [-0.012, -0.120], W + [-0.006, -0.162]], [0.0035, 0.0025], n=6, caps=False))
    g.add("finger_gap", ribbon([W + [0.006, -0.118], W + [0.010, -0.160]], [0.0035, 0.0025], n=6, caps=False))
    return g


# ------------------------------------------------------------ islet ----
def islet_path(cam) -> skia.Path:
    """A low reef islet ~2 km out, in screen space, sitting on the horizon:
    a bushy tree line with a few taller coconut palms standing out of it."""
    rng = np.random.default_rng(RNG_SEED + 4)
    k = cam.size / 2048.0
    hz = cam.horizon_row + 0.9 * k
    xs = np.linspace(-40, 420, 920)
    t = (xs + 40) / 460

    def ground(xx):
        tt = (xx + 40) / 460
        return np.sin(np.pi * np.clip(tt, 0, 1)) ** 0.7 * (4.0 + 1.5 * np.sin(tt * 7.0))

    bush = np.zeros_like(xs)
    for c in rng.uniform(-10, 400, 70):
        r = rng.uniform(3.5, 8.0)
        bush = np.maximum(bush, np.sqrt(np.clip(1 - ((xs - c) / r) ** 2, 0, 1)) * r * 0.75)
    canopy = np.sin(np.pi * np.clip(t * 1.15 - 0.05, 0, 1)) ** 0.5
    prof = ground(xs) + bush * canopy
    path = poly(np.vstack([[xs[0] * k, hz + 2 * k], np.stack([xs * k, hz - prof * k], 1), [xs[-1] * k, hz + 2 * k]]))
    for px in [48, 71, 130, 168, 182, 251, 300]:
        px = px + rng.uniform(-3, 3)
        b = np.array([px * k, hz - (ground(np.array([px]))[0] + 2.0) * k])
        ht = rng.uniform(15, 22) * k
        lean = rng.uniform(-5, 5) * k
        top = b + np.array([lean, -ht])
        midp = 0.5 * (b + top) + np.array([lean * 0.35, 0])
        for p in ribbon([b, midp, top], [1.5 * k, 1.2 * k, 1.0 * k], n=12):
            path.addPath(p)
        for j in range(8):
            a0 = np.radians(-180 + 25 * j + rng.uniform(-8, 8))
            ln = rng.uniform(6.0, 9.0) * k
            # fronds arc up and droop: start outward, end below the crown
            p1 = top + ln * 0.55 * np.array([np.cos(a0), -0.35])
            p2 = top + ln * np.array([np.cos(a0) * 0.95, 0.30 + 0.25 * abs(np.cos(a0))])
            for p in ribbon([top, p1, p2], [1.6 * k, 1.2 * k, 0.35 * k], n=10, caps=False):
                path.addPath(p)
    return path
