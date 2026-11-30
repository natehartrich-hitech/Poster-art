"""Rotated AM circular-dot halftone with a C2 quintic taper.

Each dot's size is set by the tone sampled once at its *cell centre* (true AM),
and pixels are supersampled so a dot's printed area tracks its tone all the
way to zero: tiny dots shrink and disappear, never snapping off as a hard ring.
"""
from __future__ import annotations

import numpy as np


def quintic(t):
    """C2 smootherstep: 0 and 1 with zero first and second derivatives."""
    t = np.clip(t, 0.0, 1.0)
    return t ** 3 * (t * (6 * t - 15) + 10)


def am_screen(tone_at, h: int, w: int, period: float, angle_deg: float,
              ss: int = 4, max_cov: float = 0.62, rows_per_chunk: int = 200) -> np.ndarray:
    """``tone_at(x, y)`` -> coverage in [0, 1] at float poster coordinates.

    Returns per-pixel ink coverage in [0, 1].
    """
    th = np.deg2rad(angle_deg)
    ct, st = np.cos(th), np.sin(th)

    # --- one tone value per screen cell -------------------------------------
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], np.float64)
    u_c = corners[:, 0] * ct + corners[:, 1] * st
    v_c = -corners[:, 0] * st + corners[:, 1] * ct
    iu0, iu1 = int(np.floor(u_c.min() / period)) - 1, int(np.ceil(u_c.max() / period)) + 1
    iv0, iv1 = int(np.floor(v_c.min() / period)) - 1, int(np.ceil(v_c.max() / period)) + 1
    IU, IV = np.meshgrid(np.arange(iu0, iu1 + 1), np.arange(iv0, iv1 + 1), indexing="ij")
    cu = (IU + 0.5) * period
    cv = (IV + 0.5) * period
    cx = cu * ct - cv * st
    cy = cu * st + cv * ct
    cell_cov = np.clip(tone_at(cx, cy), 0.0, max_cov)
    cell_r2 = (period ** 2) * cell_cov / np.pi

    # --- supersampled hard-disk test, each sub-sample in its own cell ---------
    out = np.zeros((h, w), np.float32)
    offs = (np.arange(ss) + 0.5) / ss
    for y0 in range(0, h, rows_per_chunk):
        y1 = min(h, y0 + rows_per_chunk)
        yy, xx = np.mgrid[y0:y1, 0:w].astype(np.float64)
        acc = np.zeros((y1 - y0, w), np.float32)
        for oy in offs:
            for ox in offs:
                sx, sy = xx + ox, yy + oy
                su = sx * ct + sy * st
                sv = -sx * st + sy * ct
                ju = np.floor(su / period).astype(np.int64)
                jv = np.floor(sv / period).astype(np.int64)
                d2 = (su - (ju + 0.5) * period) ** 2 + (sv - (jv + 0.5) * period) ** 2
                acc += (d2 <= cell_r2[ju - iu0, jv - iv0]).astype(np.float32)
        out[y0:y1] = acc / (ss * ss)
    return out
