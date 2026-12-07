"""Composition targets (output-pixel positions) resolved into metric 3D."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import OUT_PX, Camera

JEANS_W = 0.50          # clothesline / jeans plane, metres out from the wall
FIXTURE_W = 0.085       # front of the porch-light jar
BULB_W = 0.062          # bulb centre, out from the wall

# clapboards
EXPOSURE = 0.105        # 4 1/8" exposure
BOARD_PHASE = 0.012
W_BUTT, W_TOP = 0.016, 0.004
TRIM_W, TRIM_D = 0.095, 0.022


@dataclass
class Layout:
    cam: Camera
    ss: int = 1

    def __post_init__(self):
        c = self.cam
        k = c.size / OUT_PX  # output px -> render px
        # corner of the house (left edge of the corner board) at x ~ 0.285
        self.u_corner = c.solve_u(585 * k, 0.0)
        # jeans centred a little right of centre, waistband pins high
        self.u_jeans = c.solve_u(1268 * k, JEANS_W)
        zj = c.depth_at(self.u_jeans, JEANS_W)
        self.v_pin = (OUT_PX / 2 - 318) / (c.f / k) * zj
        # porch light between corner and jeans
        self.u_fix = c.solve_u(800 * k, FIXTURE_W)
        zf = c.depth_at(self.u_fix, FIXTURE_W)
        self.v_fix = (OUT_PX / 2 - 455) / (c.f / k) * zf     # canopy centre
        self.bulb = np.array([self.u_fix, self.v_fix - 0.088, BULB_W])   # wall-local
        self.bulb_world = c.world(*self.bulb)
        self.focus = zj

    def line_v(self, u):
        """Clothesline height (wall-local v) as a function of u on the jeans plane.
        Straight-ish between the pins, rising toward the posts on either side."""
        d = np.abs(np.asarray(u) - self.u_jeans) - 0.196
        soft = 0.04 * np.log1p(np.exp(d / 0.04))          # softplus kink at each pin
        left = np.asarray(u) < self.u_jeans
        slope = np.where(left, 0.072, 0.058)
        sag = 0.0035 * (1 - np.clip(np.abs(np.asarray(u) - self.u_jeans) / 0.196, 0, 1) ** 2)
        return self.v_pin + slope * soft - sag
