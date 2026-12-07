"""Stage 2 (backlit subjects): bevel-normal reconstruction and HDR shading.

Each silhouette group is rasterised at 2x, a height field is built from the
inside distance transform (round bevel), and normals are taken from its
gradient. Shading happens in linear float32: dim wrap-diffuse fill from the
sky behind the camera and from the sand, a tight Fresnel rim on edges facing
the sun, and transmission where the subject is thin (leaflets, straw brim,
fringe, the striped cotton bed).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .geom import SUN_DIR, Camera

E_FRONT = np.array([0.105, 0.090, 0.150], np.float32)   # east sky behind the lens
E_UP = np.array([0.190, 0.130, 0.175], np.float32)
E_BOUNCE = np.array([0.240, 0.160, 0.105], np.float32)  # sunlit sand below
RIM = np.array([3.4, 1.85, 0.82], np.float32)


def down2(a):
    h, w = a.shape[:2]
    return a.reshape(h // 2, 2, w // 2, 2, *a.shape[2:]).mean((1, 3))


def bevel_normals(mask2x: np.ndarray, radius_px: float, smooth: float = 1.2):
    """Unit normals (nx right, ny down, nz to viewer) from a 2x coverage mask."""
    inside = mask2x > 0.5
    d = ndimage.distance_transform_edt(inside).astype(np.float32)
    # sub-pixel edge: shift by the coverage so the bevel starts at the true edge
    d = np.where(inside, d - 0.5 + (mask2x - 0.5), 0)
    x = np.clip(d / radius_px, 0, 1)
    h = np.sqrt(np.clip(1 - (1 - x) ** 2, 0, 1)) * radius_px
    h = ndimage.gaussian_filter(h, smooth)
    gy, gx = np.gradient(h)
    n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    thin = 1 - np.clip(d / radius_px, 0, 1)            # 1 at the edge
    return n, thin


class Shader:
    def __init__(self, cam: Camera):
        self.cam = cam
        N = cam.size
        yy, xx = np.mgrid[0:N, 0:N].astype(np.float32) + 0.5
        sx, sy = cam.sun_screen()
        vx, vy = sx - xx, sy - yy
        r = np.sqrt(vx * vx + vy * vy) + 1e-3
        self.u = np.stack([vx / r, vy / r], -1)
        dx, dy, dz = cam.rays(xx, yy)
        cosg = np.clip(dx * SUN_DIR[0] + dy * SUN_DIR[1] + dz * SUN_DIR[2], -1, 1)
        self.theta = np.arccos(cosg).astype(np.float32)
        # how strongly the sun is behind this pixel
        self.prox = (np.exp(-self.theta / 0.22) + 0.10 * np.exp(-self.theta / 0.9)).astype(np.float32)

    def shade(self, mask2x, radius_px, albedo, rim_gain=1.0, trans_rgb=None, trans_gain=0.0,
              rim_power=2.2, normal_mask=None):
        # parts that overlap inside one silhouette share the normals of the
        # union, so only true outer edges catch the rim (no internal seams)
        n2, thin2 = bevel_normals(mask2x if normal_mask is None else normal_mask, radius_px)
        n = down2(n2)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6
        thin = down2(thin2)
        nx, ny, nz = n[..., 0], n[..., 1], n[..., 2]
        # wrap-diffuse fill
        fill = (E_FRONT * (0.35 + 0.65 * nz)[..., None]
                + E_UP * np.clip(-ny * 0.8 + 0.2, 0, 1)[..., None]
                + E_BOUNCE * np.clip(ny * 0.8 + 0.1, 0, 1)[..., None])
        col = np.asarray(albedo, np.float32) * fill
        # Fresnel rim on edges that face the sun
        face = nx * self.u[..., 0] + ny * self.u[..., 1]
        edge = (1 - nz) ** rim_power
        F = 0.04 + 0.96 * (1 - nz) ** 5
        rim = (edge * (0.10 + 0.90 * np.clip(face, 0, 1)) + 0.6 * F * np.clip(face, 0, 1)) * self.prox
        col = col + RIM * (rim_gain * rim)[..., None]
        if trans_rgb is not None:
            col = col + np.asarray(trans_rgb, np.float32) * (trans_gain * (0.25 + 0.75 * thin) * self.prox)[..., None]
        return col.astype(np.float32), n, thin
