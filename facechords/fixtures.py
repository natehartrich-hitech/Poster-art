"""Stage 2 — clothesline, porch light, and the night beyond the corner.

All of these are analytic in their own metric planes, evaluated only inside
a padded window around each object.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .layout import BULB_W, JEANS_W, Layout
from .noise import fbm, smoothstep
from .wall import BULB_POWER, BULB_RGB, FLASH_POWER, FLASH_RGB

LINE_R = 0.0026           # 5 mm braided cotton line
LINE_ALB = np.array([0.56, 0.54, 0.47], np.float32)


def local(cam, P):
    P = np.asarray(P, float) - cam.W0
    return np.array([P @ cam.t, P[1], P @ cam.n])


def lit(cam, lay, u, v, w, N, wrap=0.0, beam=True):
    """Flash and bulb irradiance at wall-local points with wall-local normals N."""
    out = []
    for L, power in ((local(cam, cam.F), FLASH_POWER), (lay.bulb, BULB_POWER)):
        du, dv, dw = L[0] - u, L[1] - v, L[2] - w
        r2 = du * du + dv * dv + dw * dw
        r = np.sqrt(r2)
        ndl = (N[..., 0] * du + N[..., 1] * dv + N[..., 2] * dw) / r
        e = np.clip((ndl + wrap) / (1 + wrap), 0, None) * power / r2
        out.append(e)
    if beam:
        P = cam.world(u, v, w)
        D = P - cam.F
        out[0] = out[0] * (D[..., 2] / np.linalg.norm(D, axis=-1)) ** 8
    return out


def flash_spec(cam, lay, u, v, w, N, n=60.0, k=0.9):
    """Flash catchlight off semi-gloss paint: Phong lobe about the mirror
    direction of the flash, seen from the lens."""
    Fl = local(cam, cam.F)
    C = local(cam, np.zeros(3))
    P = np.stack(np.broadcast_arrays(u, v, w), -1)
    L = Fl - P
    r2 = (L * L).sum(-1)
    L = L / np.sqrt(r2)[..., None]
    V = C - P
    V = V / np.linalg.norm(V, axis=-1, keepdims=True)
    ndl = (N * L).sum(-1)
    R = 2 * ndl[..., None] * N - L
    return k * np.clip((R * V).sum(-1), 0, 1) ** n * FLASH_POWER / r2 * (ndl > 0)


# ------------------------------------------------------------------ clothesline
def line(lay: Layout, X, Y):
    cam = lay.cam
    u, v, z = cam.hit_plane(X, Y, JEANS_W)
    vl = lay.line_v(u)
    dvdu = np.gradient(vl, axis=1) / (np.gradient(u, axis=1) + 1e-9)
    off = (v - vl) / np.sqrt(1 + dvdu ** 2)
    fp = np.abs(np.gradient(v, axis=0)) + 1e-7
    cov = np.clip((LINE_R - np.abs(off)) / fp + 0.5, 0, 1)
    o = np.clip(off / LINE_R, -1, 1)
    N = np.stack([-o * dvdu * 0, o, np.sqrt(1 - o * o)], -1).astype(np.float32)
    # three-strand lay: a helix of light and dark along the cord
    ph = u * 1000 / 6.5 + o * 0.9
    twist = 1 - 0.32 * (0.5 + 0.5 * np.cos(2 * np.pi * ph)) ** 2
    grime = 1 - 0.12 * smoothstep(-0.4, 1.2, fbm(41, u * 30, o * 2, octaves=2))
    alb = LINE_ALB * (twist * grime)[..., None]
    ef, eb = lit(cam, lay, u, v, np.full_like(u, JEANS_W), N, wrap=0.2)
    flash = alb * ef[..., None] * FLASH_RGB
    # cord fibres scatter the bulb light that hits the back of the line
    eb = eb + 0.25 * lit(cam, lay, u, v, np.full_like(u, JEANS_W), N * np.array([1, 1, -1], np.float32), wrap=0.6, beam=False)[1]
    bulb = alb * eb[..., None] * BULB_RGB
    return dict(flash=flash, bulb=bulb, alpha=cov.astype(np.float32))


def line_shadow(lay: Layout, uq, vq, pen):
    vl = lay.line_v(uq)
    return np.clip(smoothstep(LINE_R + pen, LINE_R - pen, np.abs(vq - vl)), 0, 1)


# ------------------------------------------------------------------ porch light
FIX_PLATE_W = 0.012
GLOW = 46.0          # frosted 60 W globe, scene-linear


def sd_rbox(x, y, hx, hy, r):
    qx, qy = np.abs(x) - hx + r, np.abs(y) - hy + r
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def fixture(lay: Layout, X, Y):
    """Wall-mounted jelly-jar light: cream cast plate, short elbow and cap,
    a clear jar pointing down with a wire guard, and a frosted bulb inside."""
    cam = lay.cam
    fu, fv = lay.u_fix, lay.v_fix
    shape = X.shape
    flash = np.zeros(shape + (3,), np.float32)
    bulb = np.zeros(shape + (3,), np.float32)
    emit = np.zeros(shape + (3,), np.float32)
    alpha = np.zeros(shape, np.float32)

    def plane(w):
        u, v, _ = cam.hit_plane(X, Y, w)
        x = (u - fu) * 1000
        y = (fv - v) * 1000
        fp = np.abs(np.gradient(x, axis=1)) + 1e-6
        return u, v, x, y, fp

    def over(c, a, fl, bl, em=None):
        nonlocal flash, bulb, emit, alpha
        a = a[..., None]
        flash = flash * (1 - a) + fl * a
        bulb = bulb * (1 - a) + bl * a
        emit = emit * (1 - a) + (em * a if em is not None else 0)
        alpha = alpha + (1 - alpha) * a[..., 0]

    black = np.array([0.036, 0.033, 0.030], np.float32)   # powder-coated cast aluminium
    # plate
    u, v, x, y, fp = plane(FIX_PLATE_W)
    sd = sd_rbox(x, y + 6, 52, 56, 12)
    a = np.clip(0.5 - sd / fp, 0, 1)
    edge = smoothstep(-7, 0, sd)
    gx = np.where(np.abs(x) > np.abs(y), np.sign(x), 0) * edge * 0.8
    gy = np.where(np.abs(y) >= np.abs(x), -np.sign(y), 0) * edge * 0.8
    N = np.stack([gx, gy, np.ones_like(x)], -1)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    dirt = 1 - 0.18 * smoothstep(-0.3, 1.2, fbm(51, x / 9, y / 9, octaves=3))
    alb = black * (1 + 1.5 * (1 - dirt))[..., None]
    ef, eb = lit(cam, lay, u, v, np.full_like(u, FIX_PLATE_W), N)
    sp = flash_spec(cam, lay, u, v, np.full_like(u, FIX_PLATE_W), N, n=45.0)
    from .wall import scallop
    eb = eb * scallop(lay, u, v, np.full_like(u, FIX_PLATE_W)) * smoothstep(20, 46, y)
    over(None, a, alb * ef[..., None] * FLASH_RGB + sp[..., None] * FLASH_RGB, alb * eb[..., None] * BULB_RGB)

    # elbow + cap (vertical cylinders, normals across x)
    u, v, x, y, fp = plane(0.05)
    for (hx, y0, y1, rr) in ((40, 14, 41, 7),):
        sd = sd_rbox(x, y - (y0 + y1) / 2, hx, (y1 - y0) / 2, rr)
        a = np.clip(0.5 - sd / fp, 0, 1)
        nx = np.clip(x / hx, -0.98, 0.98)
        N = np.stack([nx, np.zeros_like(nx) - 0.1, np.sqrt(1 - nx * nx)], -1)
        wc = 0.05 + 0.03 * np.sqrt(1 - nx * nx)
        ef, eb = lit(cam, lay, u, v, wc, N)
        sp = flash_spec(cam, lay, u, v, wc, N, n=35.0)
        alb = black * (1 + 1.5 * (1 - dirt))[..., None]
        # the cap's lower lip faces the globe: a hot warm rim along its bottom edge
        lipg = np.exp(-((y - 37.5) / 2.0) ** 2) * (np.abs(x) < hx - 2) * 1.6
        over(None, a, alb * ef[..., None] * FLASH_RGB + sp[..., None] * FLASH_RGB,
             alb * eb[..., None] * BULB_RGB + lipg[..., None] * np.array([1.0, 0.62, 0.30], np.float32))

    # jar: clear glass lit from inside; the frosted globe is the brightest thing in frame
    u, v, x, y, fp = plane(BULB_W)
    by = (lay.v_fix - lay.bulb[1]) * 1000
    sd = sd_rbox(x, y - 95, 41, 55, 20)
    a = np.clip(0.5 - sd / fp, 0, 1)
    rb = np.hypot(x / 27.0, (y - by) / 33.0)
    globe = np.clip((1 - rb) / (fp / 27.0) + 0.5, 0, 1)
    neck = np.clip(0.5 - sd_rbox(x, y - 50, 13, 10, 4) / fp, 0, 1)
    glass = 0.10 + 1.1 * np.exp(-np.maximum(rb - 1, 0) / 0.55)
    fres = np.exp(-((np.abs(x) - 38.5) / 2.2) ** 2) * 0.9 + np.exp(-((y - 148) / 2.5) ** 2) * 0.5 * (np.abs(x) < 30)
    hot = GLOW * (0.75 + 0.25 * np.exp(-(rb / 0.6) ** 2))
    e_rgb = np.array([1.0, 0.70, 0.38], np.float32)
    em = (glass + fres)[..., None] * e_rgb * (1 - globe[..., None]) + hot[..., None] * np.array([1.0, 0.86, 0.66], np.float32) * globe[..., None]
    em = em * (1 - neck[..., None]) + neck[..., None] * np.array([0.35, 0.22, 0.10], np.float32) * 2.0
    # flash catchlight on the glass, up-left (the flash sits up-left of the lens)
    spec = np.exp(-(((x + 19) / 4.0) ** 2 + ((y - 70) / 10.0) ** 2)) * 2.2
    spec += np.exp(-(((x - 33) / 1.6) ** 2 + ((y - 95) / 22.0) ** 2)) * 0.25
    over(None, a, (spec[..., None] * FLASH_RGB).astype(np.float32), np.zeros(shape + (3,), np.float32), em.astype(np.float32))

    # wire guard in front of the glass: dark rods, rim-lit by the globe behind them
    u, v, x, y, fp = plane(BULB_W)       # same plane as the glass so the guard registers to it
    rods = np.zeros_like(x)
    for xc in (-34.5, -15.0, 15.0, 34.5):
        rods = np.maximum(rods, np.clip(1.9 - np.abs(x - xc) / 1.0, 0, 1) * (y > 42) * (y < 150))
    for yc in (96.0, 148.0):
        rods = np.maximum(rods, np.clip(1.9 - np.abs(y - yc) / 1.0, 0, 1) * (np.abs(x) < 39))
    rods = np.clip(rods, 0, 1)
    steel = np.array([0.06, 0.06, 0.06], np.float32)
    Nf = np.dstack([np.zeros_like(x), np.zeros_like(x), np.ones_like(x)])
    ef, eb = lit(cam, lay, u, v, np.full_like(u, BULB_W + 0.045), Nf)
    over(None, rods, steel * ef[..., None] * FLASH_RGB, steel * eb[..., None] * BULB_RGB * 0.05,
         (np.array([1.0, 0.6, 0.3], np.float32) * 0.03))
    return dict(flash=flash, bulb=bulb, emit=emit, alpha=alpha)


# ------------------------------------------------------------------ night
SODIUM = np.array([1.0, 0.42, 0.10], np.float32)
CAM_H = 1.45             # lens height above the lawn (m)


def night(cam, cover: np.ndarray, seed: int = 21):
    """The yard beyond the corner, at output resolution. A town sky a hair
    above black, a treeline in silhouette ~60 m off with one sodium
    streetlight warming the leaves near it, a lit window, the lawn falling
    off into the dark under the flash, and fireflies."""
    size = cam.size
    X, Y = cam.ray_grid()
    yy = np.arange(size, dtype=np.float32)[:, None] * np.ones((1, size), np.float32)
    xx = np.ones((size, 1), np.float32) * np.arange(size, dtype=np.float32)[None, :]
    hor = size / 2                                   # level camera: horizon mid-frame
    # sky: navy, warming toward the horizon from town glow
    above = np.clip((hor - yy) / size, 0, 1)
    sky = (np.array([0.0016, 0.0018, 0.0030], np.float32)
           + np.array([0.0200, 0.0132, 0.0072], np.float32) * np.exp(-above[..., None] / 0.12))
    # treeline ~60 m away: irregular crowns, leafy fine edge
    xs = np.arange(size, dtype=np.float32)
    prof = (205 + 70 * fbm(seed, xs / 140.0, np.zeros_like(xs), octaves=2)
            + 34 * fbm(seed + 1, xs / 32.0, np.zeros_like(xs), octaves=3)
            + 7 * fbm(seed + 2, xs / 4.0, np.zeros_like(xs), octaves=2))
    top = hor - prof
    leafy = 6 * fbm(seed + 3, xx / 3.0, yy / 3.0, octaves=2)
    tree = np.clip((yy - top[None, :] + leafy) / 1.5, 0, 1) * (yy < hor + 2)
    lamp = np.array([168.0, hor - 300.0])
    rl = np.hypot(xx - lamp[0], yy - lamp[1])
    canopy = 0.0007 + 0.030 * np.exp(-rl / 42.0) * (0.6 + 0.4 * smoothstep(-0.6, 0.8, fbm(seed + 4, xx / 5.0, yy / 5.0, octaves=3)))
    trees = canopy[..., None] * np.array([1.0, 0.55, 0.22], np.float32)
    # lawn: only the flash reaches it, and only near the bottom of frame
    below = Y < -1e-4
    z = np.where(below, CAM_H / np.maximum(-Y, 1e-4), 1e3)
    gx = X * z
    r2 = gx ** 2 + (CAM_H + 0.06) ** 2 + z ** 2
    ndl = (CAM_H + 0.06) / np.sqrt(r2)
    beam = (z / np.sqrt(r2)) ** 8
    Ef = FLASH_POWER * ndl / r2 * beam
    detail = np.clip(1.4 - z / 6.0, 0, 1)            # fine octaves fade before they alias
    clump = fbm(seed + 5, gx * 3.0, z * 3.0, octaves=3) + detail * 0.8 * fbm(seed + 6, gx * 22.0, z * 22.0, octaves=2)
    galb = np.array([0.045, 0.060, 0.028], np.float32) * (1 + 0.35 * clump[..., None])
    lawn = galb * (Ef[..., None] * FLASH_RGB + 0.0012 * SODIUM) * below[..., None]
    ground = np.where(below[..., None], lawn, sky)
    yard = ground * (1 - tree[..., None]) + trees * tree[..., None]

    pts = np.zeros((size, size, 3), np.float32)
    pts[int(lamp[1]), int(lamp[0])] += SODIUM * 300.0
    for wx in (402, 407, 412):
        for wy in (hor - 22, hor - 18):
            pts[int(wy), wx] += np.array([1.0, 0.78, 0.50], np.float32) * 9.0
    pts[int(hor - 9), 60] += np.array([0.85, 0.85, 1.0], np.float32) * 18.0

    rng = np.random.default_rng(seed)
    flies = [(126, 1188, 0.9), (330, 1062, 0.6), (468, 1302, 1.0), (248, 1452, 0.7), (64, 1336, 0.45)]
    fl = np.zeros((size, size, 3), np.float32)
    col = np.array([0.72, 1.0, 0.22], np.float32)
    for (fx, fy, br) in flies:
        n = 90
        ang = rng.uniform(0, 2 * np.pi)
        L = rng.uniform(22, 46)
        curv = rng.uniform(-0.06, 0.06)
        x, y = float(fx), float(fy)
        for i in range(n):
            t = i / (n - 1)
            a = ang + curv * L * t + 0.4 * np.sin(6 * t)
            x += np.cos(a) * L / n
            y += np.sin(a) * L / n
            e = np.clip(np.sin(np.pi * t * 1.1), 0, None) ** 3 * (0.8 + 0.2 * rng.random())
            fl[int(y), int(x)] += col * e * 6.0 * br
    fl = ndimage.gaussian_filter(fl, (0.9, 0.9, 0))
    m = (1 - cover[..., None])
    return yard * m, pts * m, fl * m
