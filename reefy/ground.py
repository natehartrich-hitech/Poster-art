"""Stage 2 — vectorised metric ray projector for sky, sea, swash and sand.

Every pixel's ray is intersected with the plane Y = 0. Textures are
evaluated in world metres, and each one is faded before its wavelength drops
below twice the pixel's ground footprint (Nyquist). The variance lost to that
filtering is folded into the specular roughness, so the far sea goes from
discrete glints to a smooth glitter column instead of aliasing.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .geom import CAM_H, SUN_DIR, Camera
from .noise import fbm, nyquist_weight, vnoise
from .sky import Sky

# sun as a light source (not the display disc)
E_SUN = 3.4 * np.array([1.0, 0.60, 0.33], np.float32)
E_AMB = np.array([0.40, 0.29, 0.38], np.float32)   # sky dome irradiance / pi
SPEC_E = 0.110                                     # sun spec energy (disc radiance x solid angle)
SAND = np.array([0.50, 0.37, 0.255], np.float32)
WRACK = np.array([0.050, 0.040, 0.026], np.float32)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def shore_z(x):
    return (12.9 + 0.55 * np.sin(0.33 * x + 0.4) + 0.22 * np.sin(0.95 * x + 1.7)
            + 0.06 * vnoise(x / 0.9, np.full_like(x, 3.3), 555))


# ------------------------------------------------------------ waves ----
def _waves(seed):
    rng = np.random.default_rng(seed)
    comps = []
    wls = np.geomspace(14.0, 0.035, 26) * rng.uniform(0.85, 1.15, 26)
    for i, wl in enumerate(wls):
        spread = 0.45 + 0.9 * (i / len(wls))
        ang = np.pi / 2 + 0.10 + rng.normal(0, spread)    # travelling towards shore
        slope = 0.022 if wl > 4 else 0.040
        comps.append((wl, np.cos(ang), np.sin(ang), slope, rng.uniform(0, 2 * np.pi)))
    return comps


# ------------------------------------------------------- footprints ----
def _footprints():
    """A trail of bare footprints from the camera to the hammock, weathered."""
    out = []
    start = np.array([0.55, 3.0])
    end = np.array([-0.95, 8.85])
    n = 10
    d = (end - start) / np.linalg.norm(end - start)
    perp = np.array([d[1], -d[0]])
    for i in range(n):
        f = i / (n - 1)
        c = start + (end - start) * f + perp * (0.085 if i % 2 else -0.085)
        c = c + 0.06 * np.array([np.sin(i * 1.7), np.cos(i * 2.3)])
        ang = np.arctan2(d[1], d[0]) + (0.12 if i % 2 else -0.12)
        out.append((c[0], c[1], ang, 0.80 + 0.2 * np.sin(i)))
    return out


FOOTPRINTS = _footprints()


def extra_height(X, Z):
    """Footprints and the sand mound at the palm's base (metres)."""
    h = np.zeros_like(X, dtype=np.float32)
    for (cx, cz, ang, depth) in FOOTPRINTS:
        dx, dz = X - cx, Z - cz
        m = (np.abs(dx) < 0.3) & (np.abs(dz) < 0.3)
        if not np.any(m):
            continue
        u = (dx[m] * np.cos(ang) + dz[m] * np.sin(ang))
        v = (-dx[m] * np.sin(ang) + dz[m] * np.cos(ang))
        # weathered: one soft elongated hollow, a little deeper at the heel,
        # edges blurred by wind (no crisp heel/forefoot split survives)
        wob = 0.10 * np.sin(u * 40.0 + cx * 7) * np.sin(v * 55.0 + cz * 5)
        r = np.sqrt((u / 0.135) ** 2 + ((v - 0.006 * np.sign(u)) / (0.050 + 0.012 * np.tanh(u / 0.05))) ** 2) + wob
        dep = -0.0075 * depth * np.clip(1 - r * r, 0, 1) ** 2 * (1 + 0.35 * np.clip(-u / 0.1, -1, 1))
        rimh = 0.0018 * depth * np.exp(-((r - 1.15) / 0.30) ** 2)
        h[m] += dep + rimh
    bx, bz = 2.66, 9.35
    rr = np.sqrt((X - bx) ** 2 + ((Z - bz) * 1.2) ** 2)
    h += 0.07 * np.exp(-(rr / 0.55) ** 2)
    return h


# ----------------------------------------------------------- render ----
class Ground:
    def __init__(self, cam: Camera, sky: Sky, shadow: np.ndarray, shadow_xf, ss: int, seed: int):
        self.cam = cam
        self.sky = sky
        self.shadow = shadow            # coverage map: 1 = shadowed
        self.sxf = shadow_xf            # (x0, z0, res)
        self.ss = ss
        self.seed = seed
        self.waves = _waves(seed + 11)

    def _lit(self, X, Z):
        x0, z0, res = self.sxf
        c = (X - x0) / res - 0.5
        r = (Z - z0) / res - 0.5
        occ = ndimage.map_coordinates(self.shadow, [r, c], order=1, mode="constant", cval=0.0)
        return 1.0 - occ

    # ---------------------------------------------------------- sea ----
    def sea(self, d, t, X, Z, foot_ang):
        dx, dy, dz = d
        sin_g = np.maximum(-dy, 1e-4)
        gx = np.zeros_like(X, dtype=np.float32)
        gz = np.zeros_like(gx)
        lost = np.zeros_like(gx)
        base = (t * foot_ang).astype(np.float32)
        for (wl, kx, kz, slope, ph) in self.waves:
            fp = base * np.sqrt(kx * kx + (kz / sin_g) ** 2)
            w = nyquist_weight(wl, fp)
            k = 2 * np.pi / wl
            c = np.cos(k * (kx * X + kz * Z) + ph).astype(np.float32)
            gx += w * slope * kx * c
            gz += w * slope * kz * c
            lost += (1 - w * w) * slope * slope * 0.5
        # a little noise chop so the sinusoids never read as a grid
        nfp = base / sin_g
        # wind chop: crests elongated along x
        n, nx, nz, nl = fbm(X / 2.2, Z, 1.1, 7, nfp, seed=self.seed + 3, deriv=True, gain=0.62)
        gx += 0.050 * nx / 2.2
        gz += 0.050 * nz
        lost += nl * 0.050 ** 2 * 6
        sig2 = 0.0012 + lost
        nrm = np.stack([-gx, np.ones_like(gx), -gz], -1)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        v = -np.stack([dx, dy, dz], -1)
        ndv = np.clip((nrm * v).sum(-1), 1e-3, 1)
        F = 0.02 + 0.98 * (1 - ndv) ** 5
        R = 2 * ndv[..., None] * nrm - v
        R[..., 1] = np.maximum(R[..., 1], 0.0025)
        R /= np.linalg.norm(R, axis=-1, keepdims=True)
        rfoot = foot_ang + 1.6 * np.sqrt(sig2)
        # glossy reflection: average four rays spread vertically by the slope
        # variance the Nyquist filter removed (so far reflections streak)
        Lr = np.zeros(R.shape, np.float32)
        spread = 2.0 * np.sqrt(np.maximum(sig2 - 0.0012, 0))
        for k in (-1.5, -0.5, 0.5, 1.5):
            Rk = R.copy()
            Rk[..., 1] = np.maximum(R[..., 1] + k * 0.55 * spread, 0.0025)
            Rk /= np.linalg.norm(Rk, axis=-1, keepdims=True)
            Lr += 0.25 * self.sky.radiance(Rk[..., 0], Rk[..., 1], Rk[..., 2], rfoot, with_sun=False)
        # Beckmann sun glitter
        L = SUN_DIR.astype(np.float32)
        hv = v + L
        hv /= np.linalg.norm(hv, axis=-1, keepdims=True)
        ch = np.clip((nrm * hv).sum(-1), 1e-3, 1)
        t2 = (1 - ch * ch) / (ch * ch)
        m2 = 2 * sig2
        D = np.exp(-t2 / m2) / (np.pi * m2 * ch ** 4)
        vh = np.clip((v * hv).sum(-1), 0, 1)
        Fs = 0.02 + 0.98 * (1 - vh) ** 5
        spec = Fs * D * SPEC_E / (4 * ndv)
        body = np.array([0.010, 0.019, 0.024], np.float32)
        col = F[..., None] * Lr + (1 - F[..., None]) * body + spec[..., None] * self.sky_sun_rgb()
        # aerial perspective towards the horizon haze
        fog = 1 - np.exp(-t / 2600.0)
        hz, _ = self.sky.clear(dx, np.zeros_like(dy), dz)
        return col * (1 - fog[..., None]) + hz * fog[..., None]

    def sky_sun_rgb(self):
        return np.array([1.0, 0.62, 0.30], np.float32)

    # --------------------------------------------------------- sand ----
    def sand(self, d, t, X, Z, foot_ang, ds):
        dx, dy, dz = d
        sin_g = np.maximum(-dy, 1e-4)
        fp = (t * foot_ang / sin_g).astype(np.float32)
        # broad undulation + wind ripples + grain
        h1, g1x, g1z, _ = fbm(X, Z, 2.6, 3, fp, seed=self.seed + 21, deriv=True)
        warp, _ = fbm(X, Z, 0.7, 2, fp, seed=self.seed + 22)
        warp2, _ = fbm(X, Z, 0.25, 2, fp, seed=self.seed + 32)
        rw = 0.085
        ph = 2 * np.pi * (Z + 0.16 * X + 0.32 * warp + 0.05 * warp2) / rw
        dry = smoothstep(-2.3, -2.9, ds)
        ramp, _ = fbm(X, Z, 1.2, 2, fp, seed=self.seed + 23)
        ramp = smoothstep(-0.25, 0.35, ramp) * dry
        wr = nyquist_weight(rw, fp) * ramp
        rip_a = 0.0011
        sharp = np.sin(ph) + 0.30 * np.sin(2 * ph + 0.7)
        drip = np.cos(ph) + 0.60 * np.cos(2 * ph + 0.7)
        hg, ggx, ggz, glost = fbm(X, Z, 0.018, 3, fp, seed=self.seed + 24, deriv=True)
        gx = 0.045 * g1x + wr * rip_a * drip * (2 * np.pi / rw) * 0.10 + 0.0012 * ggx
        gz = 0.045 * g1z + wr * rip_a * drip * (2 * np.pi / rw) + 0.0012 * ggz
        # footprints and the trunk mound (finite differences on analytic shapes)
        e = 0.004
        h0 = extra_height(X, Z)
        gx += (extra_height(X + e, Z) - h0) / e
        gz += (extra_height(X, Z + e) - h0) / e
        frag, fcol, fgx, fgz = self.fragments(X, Z, fp, ds)
        gx += fgx
        gz += fgz
        nrm = np.stack([-gx, np.ones_like(gx), -gz], -1)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        L = SUN_DIR.astype(np.float32)
        ndl = np.clip((nrm * L).sum(-1), 0, None)
        ny = nrm[..., 1]
        lit = self._lit(X, Z)

        # albedo: low-frequency mottling, grain speckle, wrack line, wetness
        mott, _ = fbm(X, Z, 1.8, 3, fp, seed=self.seed + 25)
        spk, _ = fbm(X, Z, 0.006, 2, fp, seed=self.seed + 26)
        alb = SAND * (1 + 0.10 * mott[..., None]) * (1 + 0.22 * spk[..., None])
        band = smoothstep(-3.70, -3.50, ds + 0.15 * warp) * smoothstep(-3.00, -3.20, ds + 0.15 * warp)
        clump, _ = fbm(X / 0.6, Z / 0.4, 0.16, 4, fp, seed=self.seed + 27, gain=0.6)
        wk = smoothstep(0.10, 0.30, clump + 0.20 * band - 0.12) * band * 0.9
        stray, _ = fbm(X, Z, 0.09, 3, fp, seed=self.seed + 28)
        wk = np.maximum(wk, smoothstep(0.62, 0.78, stray) * smoothstep(-6.5, -3.5, ds) * 0.7)
        alb = alb * (1 - wk[..., None]) + WRACK * wk[..., None]
        alb = alb * (1 - frag[..., None]) + fcol * frag[..., None]
        wet = smoothstep(-2.35, -1.35, ds)
        alb = alb * (1 - 0.48 * wet[..., None])

        # contact occlusion around the trunk base
        rr = np.sqrt((X - 2.40) ** 2 + ((Z - 9.35) * 1.6) ** 2)
        ao = 1 - 0.45 * np.exp(-(rr / 0.35) ** 2)
        # the sky dome is far brighter on the sun side: slopes that face it
        # get more skylight, so ripples still read inside cast shadows
        lh = np.array([SUN_DIR[0], SUN_DIR[2]], np.float32)
        lh /= np.linalg.norm(lh)
        tilt = nrm[..., 0] * lh[0] + nrm[..., 2] * lh[1]
        amb = E_AMB * np.clip(0.55 + 0.45 * ny + 2.2 * tilt, 0.25, 2.0)[..., None] * ao[..., None]
        col = alb * (amb + E_SUN * (ndl * lit)[..., None])

        # wet sand and the swash sheet reflect the sky
        v = -np.stack([dx, dy, dz], -1)
        ndv = np.clip((nrm * v).sum(-1), 1e-3, 1)
        sheet = smoothstep(-1.25, -0.95, ds + 0.18 * warp)
        F = 0.02 + 0.98 * (1 - ndv) ** 5
        refl_k = wet * (0.35 + 0.65 * sheet)
        nsm = nrm * 0.0 + np.array([0, 1, 0], np.float32)
        nmix = nrm * (1 - sheet[..., None] * 0.8) + nsm * sheet[..., None] * 0.8
        nmix /= np.linalg.norm(nmix, axis=-1, keepdims=True)
        R = 2 * (nmix * v).sum(-1)[..., None] * nmix - v
        R[..., 1] = np.maximum(R[..., 1], 0.003)
        R /= np.linalg.norm(R, axis=-1, keepdims=True)
        rough = 0.012 + 0.03 * (1 - sheet)
        Lr = self.sky.radiance(R[..., 0], R[..., 1], R[..., 2], foot_ang + rough, with_sun=False)
        hv = v + L
        hv /= np.linalg.norm(hv, axis=-1, keepdims=True)
        ch = np.clip((nmix * hv).sum(-1), 1e-3, 1)
        m2 = 2 * (0.004 + 0.02 * (1 - sheet))
        D = np.exp(-((1 - ch * ch) / (ch * ch)) / m2) / (np.pi * m2 * ch ** 4)
        spec = 0.5 * D * SPEC_E / (4 * ndv) * lit
        col = col * (1 - (F * refl_k)[..., None]) + (F * refl_k)[..., None] * Lr \
            + (refl_k * spec)[..., None] * self.sky_sun_rgb()

        # foam: lacy lapping edge and a thin broken line where a wavelet spills
        lace, _ = fbm(X / 0.7, Z, 0.22, 4, fp, seed=self.seed + 29)
        edge = smoothstep(-0.95, -0.80, ds + 0.10 * warp) * smoothstep(-0.25, -0.55, ds)
        foam = np.clip(edge * smoothstep(-0.15, 0.25, lace + 0.15 * edge), 0, 1)
        foam_col = 0.78 * (E_AMB * 1.15 + 0.35 * E_SUN * lit[..., None])
        col = col * (1 - foam[..., None]) + foam_col * foam[..., None]
        return col

    def fragments(self, X, Z, fp, ds):
        """Sparse shell chips and pebbles, hashed per 12 cm world cell."""
        cell = 0.12
        frag = np.zeros_like(X, dtype=np.float32)
        fcol = np.zeros(X.shape + (3,), np.float32)
        gx = np.zeros_like(frag)
        gz = np.zeros_like(frag)
        ix = np.floor(X / cell)
        iz = np.floor(Z / cell)
        for oi in (0, 1):
            for oj in (0, 1):
                cx_i, cz_i = ix - oi, iz - oj
                hsh = (vnoise(cx_i + 0.0, cz_i + 0.0, self.seed + 301) + 1) / 2
                present = hsh < 0.16
                if not np.any(present):
                    continue
                ox = (vnoise(cx_i, cz_i, self.seed + 302) + 1) / 2
                oz = (vnoise(cx_i, cz_i, self.seed + 303) + 1) / 2
                rad = 0.006 + 0.008 * (vnoise(cx_i, cz_i, self.seed + 304) + 1) / 2
                kind = vnoise(cx_i, cz_i, self.seed + 305)
                px = (cx_i + 0.5 + 0.9 * (ox - 0.5)) * cell
                pz = (cz_i + 0.5 + 0.9 * (oz - 0.5)) * cell
                dx, dz = X - px, (Z - pz) * 1.3
                r = np.sqrt(dx * dx + dz * dz)
                aa = np.maximum(fp, 1e-4)
                cov = np.clip((rad - r) / aa + 0.5, 0, 1) * present * nyquist_weight(rad * 2.5, fp)
                cov *= smoothstep(-0.9, -1.4, ds)
                shell = kind > -0.2
                col = np.where(shell[..., None], np.array([0.80, 0.68, 0.56], np.float32),
                               np.array([0.16, 0.12, 0.10], np.float32))
                frag = np.maximum(frag, cov)
                fcol = fcol * (1 - cov[..., None]) + col * cov[..., None]
                inside = r < rad
                a = 0.35
                gx += np.where(inside, -2 * a * dx / rad, 0) * cov
                gz += np.where(inside, -2 * a * dz / rad, 0) * cov
        return frag, fcol, gx, gz

    def foam_in_sea(self, X, Z, ds, fp, col, t):
        """Sea-side foam: the lapping crest and a spilling wavelet further out."""
        lace, _ = fbm(X / 0.8, Z, 0.30, 4, fp, seed=self.seed + 30)
        wob, _ = fbm(X, Z, 3.0, 2, fp, seed=self.seed + 31)
        crest = np.exp(-((ds - 0.12 - 0.10 * wob) / 0.16) ** 2)
        spill = np.exp(-((ds - 2.7 - 0.5 * wob) / 0.10) ** 2) * smoothstep(0.0, 0.4, wob + 0.25)
        f = np.clip(crest * smoothstep(-0.2, 0.3, lace + 0.3) + 0.8 * spill * smoothstep(0.05, 0.45, lace), 0, 1)
        f *= np.exp(-t / 80.0)
        foam_col = 0.80 * (E_AMB * 1.2 + 0.45 * E_SUN)
        return col * (1 - f[..., None]) + foam_col * f[..., None]

    # -------------------------------------------------------- driver ----
    def render(self, chunk_rows=256):
        cam = self.cam
        N = cam.size
        ss = self.ss
        M = N * ss
        foot_ang = 1.0 / (cam.f * ss)
        out = np.zeros((N, N, 3), np.float32)
        depth = np.zeros((N, N), np.float32)
        step = chunk_rows * ss
        for r0 in range(0, M, step):
            r1 = min(M, r0 + step)
            yy, xx = np.mgrid[r0:r1, 0:M].astype(np.float64)
            px = (xx + 0.5) / ss
            py = (yy + 0.5) / ss
            dx, dy, dz = cam.rays(px, py)
            col = np.zeros(dx.shape + (3,), np.float32)
            dep = np.full(dx.shape, 1e5, np.float32)
            sky = dy >= 0
            if np.any(sky):
                col[sky] = self.sky.radiance(dx[sky], dy[sky], dz[sky], foot_ang)
            g = ~sky
            if np.any(g):
                gdx, gdy, gdz = dx[g], dy[g], dz[g]
                t = CAM_H / np.maximum(-gdy, 1e-6)
                X = gdx * t
                Z = gdz * t
                ds = Z - shore_z(X)
                sea = ds > 0
                gc = np.zeros(gdx.shape + (3,), np.float32)
                if np.any(sea):
                    s = sea
                    c = self.sea((gdx[s], gdy[s], gdz[s]), t[s], X[s], Z[s], foot_ang)
                    fp = (t[s] * foot_ang / np.maximum(-gdy[s], 1e-4)).astype(np.float32)
                    gc[s] = self.foam_in_sea(X[s], Z[s], ds[s], fp, c, t[s])
                if np.any(~sea):
                    s = ~sea
                    gc[s] = self.sand((gdx[s], gdy[s], gdz[s]), t[s], X[s], Z[s], foot_ang, ds[s])
                col[g] = gc
                # camera-axis depth for the depth of field
                dep[g] = (t * (gdy * np.sin(0.0) + gdz)).astype(np.float32)
            rr = slice(r0 // ss, r1 // ss)
            out[rr] = col.reshape((r1 - r0) // ss, ss, N, ss, 3).mean((1, 3))
            depth[rr] = np.exp(np.log(dep).reshape((r1 - r0) // ss, ss, N, ss).mean((1, 3)))
        return out, depth
