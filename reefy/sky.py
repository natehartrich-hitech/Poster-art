"""Linear-HDR sunset sky as a function of view direction.

Used both for direct sky pixels and for every reflected ray off the sea and
wet sand, so clouds, glow and the far islet all reflect consistently.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .geom import SUN_DIR, SUN_RADIUS
from .noise import fbm

# elevation (deg) -> linear RGB of the clear sky, sun-side azimuth
_EL = np.array([0.0, 1.2, 3.5, 7.0, 12.0, 18.0, 26.0, 40.0])
_SKY = np.array([
    [1.10, 0.62, 0.36],
    [0.95, 0.50, 0.30],
    [0.72, 0.36, 0.25],
    [0.46, 0.22, 0.21],
    [0.20, 0.096, 0.150],
    [0.094, 0.057, 0.115],
    [0.050, 0.036, 0.088],
    [0.028, 0.024, 0.062],
], np.float32)

SUN_RGB = np.array([1.0, 0.50, 0.17], np.float32)
SUN_DISC = 34.0                    # display radiance of the disc
GLOW_RGB = np.array([1.0, 0.60, 0.27], np.float32)
CLOUD_H = 1900.0                   # stratus deck height (m)


def _lerp_el(el_deg):
    out = np.empty(el_deg.shape + (3,), np.float32)
    for k in range(3):
        out[..., k] = np.interp(el_deg, _EL, _SKY[:, k])
    return out


class Sky:
    def __init__(self, cam, islet_mask: np.ndarray | None, seed: int):
        self.cam = cam
        self.seed = seed
        self.islet = islet_mask          # screen-space coverage at cam.size
        self.pix_ang = 1.0 / cam.f       # radians per output pixel

    # ----------------------------------------------------------------
    def clear(self, dx, dy, dz):
        el = np.degrees(np.arcsin(np.clip(dy, 0.0, 1.0)))
        base = _lerp_el(el)
        az = np.arctan2(dx, dz)
        saz = np.arctan2(SUN_DIR[0], SUN_DIR[2])
        daz = np.degrees(np.abs(az - saz))
        # the anti-solar side of the sky is cooler and dimmer near the horizon
        side = 0.70 + 0.30 * np.exp(-(daz / 38.0) ** 2)
        base = base * side[..., None]
        cos_g = np.clip(dx * SUN_DIR[0] + dy * SUN_DIR[1] + dz * SUN_DIR[2], -1, 1)
        g = np.arccos(cos_g)
        # forward-scatter (Mie) aureole, strongest along the horizon
        haze = np.exp(-np.clip(el, 0, None) / 9.0)
        glow = (2.6 * np.exp(-g / 0.030) + 1.1 * np.exp(-g / 0.078)
                + 0.20 * np.exp(-g / 0.32) * (0.3 + 0.7 * haze))
        # dense horizon haze band
        band = 0.32 * np.exp(-np.clip(el, 0, None) / 1.1) * (0.5 + 0.5 * np.exp(-(daz / 30.0) ** 2))
        return base + glow[..., None] * GLOW_RGB + band[..., None] * np.array([1.0, 0.72, 0.50], np.float32), g

    def sun(self, g, extra_ang=0.0):
        """Anti-aliased limb-darkened disc (``extra_ang`` widens the filter)."""
        w = self.pix_ang * 0.75 + extra_ang
        cov = np.clip((SUN_RADIUS - g) / w * 0.5 + 0.5, 0, 1)
        mu = np.sqrt(np.clip(1 - (g / SUN_RADIUS) ** 2, 0, 1))
        limb = 0.55 + 0.45 * mu
        return (cov * limb * SUN_DISC)[..., None] * SUN_RGB

    def clouds(self, dx, dy, dz, foot_ang):
        """Sunset stratus: long thin streaks on a deck at CLOUD_H.

        Returns coverage and the cloud radiance. ``foot_ang`` is the angular
        pixel footprint, turned into a deck footprint so far-off streaks are
        Nyquist-filtered instead of aliasing into the horizon.
        """
        dyc = np.maximum(dy, 0.012)
        t = CLOUD_H / dyc
        cx = dx * t
        cz = dz * t
        foot = t * foot_ang / dyc            # along-depth footprint on the deck
        # stretched domain: long in x, thin in depth
        n1, _ = fbm(cx / 5.5, cz, 2600.0, 6, foot, seed=self.seed + 7, gain=0.55)
        n2, _ = fbm(cx / 2.0, cz, 900.0, 4, foot, seed=self.seed + 31, gain=0.5)
        el = np.degrees(np.arcsin(np.clip(dy, 0, 1)))
        env = (np.clip((el - 1.6) / 2.5, 0, 1)
               * np.exp(-np.clip(el - 9.0, 0, None) / 6.0))
        dens = (0.62 * n1 + 0.38 * n2)
        cov = np.clip((dens - 0.06) / 0.30, 0, 1)
        cov = cov * cov * (3 - 2 * cov) * env * 0.92
        cos_g = np.clip(dx * SUN_DIR[0] + dy * SUN_DIR[1] + dz * SUN_DIR[2], -1, 1)
        g = np.arccos(cos_g)
        # underlit by the low sun: gold near it, ash-violet away from it
        near = np.exp(-g / 0.20)
        lining = np.exp(-g / 0.06) * (1 - cov) * 4.0
        body = (np.array([0.20, 0.085, 0.11], np.float32) * (1 - near[..., None])
                + np.array([1.05, 0.48, 0.20], np.float32) * near[..., None])
        col = body + lining[..., None] * GLOW_RGB
        return cov, col

    def islet_at(self, dx, dy, dz):
        if self.islet is None:
            return np.zeros(np.shape(dx), np.float32)
        px, py = self.cam.project_dir(dx, dy, dz)
        return ndimage.map_coordinates(self.islet, [py - 0.5, px - 0.5],
                                       order=1, mode="constant", cval=0.0)

    # ----------------------------------------------------------------
    def radiance(self, dx, dy, dz, foot_ang, with_sun=True, sun_blur=0.0):
        base, g = self.clear(dx, dy, dz)
        cov, ccol = self.clouds(dx, dy, dz, foot_ang)
        col = base
        if with_sun:
            col = col + self.sun(g, sun_blur) * (1 - cov[..., None]) ** 2
        col = col * (1 - cov[..., None]) + ccol * cov[..., None]
        isl = self.islet_at(dx, dy, dz)
        if np.any(isl > 0):
            hz, _ = self.clear(dx, np.zeros_like(dy), dz)
            isl_col = 0.30 * hz + np.array([0.020, 0.010, 0.022], np.float32)
            col = col * (1 - isl[..., None]) + isl_col * isl[..., None]
        return col.astype(np.float32)
