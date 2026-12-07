"""Stage 2 — metric pinhole camera and plane homographies.

World frame: +X right, +Y up, +Z forward, camera at the origin, level.
A 28 mm lens on a 24 x 24 mm square crop of a 35 mm frame (compact
point-and-shoot), so the horizontal half field is atan(12/28).

The house wall is a plane yawed so its left end (the corner) recedes.
Wall-local coordinates (u, v, w): u along the clapboards (right), v up
(metres above lens height), w out of the wall toward the camera.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import skia

OUT_PX = 2048
FOCAL_MM = 28.0
CROP_MM = 24.0
APERTURE_N = 3.5


@dataclass
class Camera:
    size: int                      # render size in px (OUT_PX * supersample)
    wall_dist: float = 2.30        # metres from lens to wall at image centre
    yaw_deg: float = -14.0         # negative: wall recedes toward the left
    flash: tuple = (-0.05, 0.06, 0.0)   # flash tube relative to lens (m)

    def __post_init__(self):
        self.f = (self.size / 2) / math.tan(math.atan((CROP_MM / 2) / FOCAL_MM))
        th = math.radians(self.yaw_deg)
        self.t = np.array([math.cos(th), 0.0, math.sin(th)])   # wall u axis
        self.y = np.array([0.0, 1.0, 0.0])
        self.n = np.array([math.sin(th), 0.0, -math.cos(th)])  # out of wall, toward camera
        self.W0 = np.array([0.0, 0.0, self.wall_dist])
        self.F = np.array(self.flash, float)
        self.K = np.array([[self.f, 0, self.size / 2], [0, -self.f, self.size / 2], [0, 0, 1.0]])

    # ---------------------------------------------------------------- geometry
    def world(self, u, v, w):
        u, v, w = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float), np.asarray(w, float))
        return (self.W0 + u[..., None] * self.t + v[..., None] * self.y + w[..., None] * self.n)

    def project(self, P):
        P = np.asarray(P, float)
        x = self.size / 2 + self.f * P[..., 0] / P[..., 2]
        y = self.size / 2 - self.f * P[..., 1] / P[..., 2]
        return np.stack([x, y], -1)

    def plane_H(self, w: float, scale: float = 1.0) -> np.ndarray:
        """3x3 homography: plane (u, v)*scale  ->  image px, for the plane at offset w.
        ``scale`` lets callers work in mm (scale=1e-3)."""
        M = np.stack([self.t * scale, self.y * scale, self.W0 + w * self.n], axis=1)
        return self.K @ M

    def ray_grid(self, y0=0, y1=None):
        """Unnormalised ray directions for pixel centres, rows y0..y1."""
        y1 = self.size if y1 is None else y1
        xs = (np.arange(self.size, dtype=np.float32) + 0.5 - self.size / 2) / self.f
        ys = -(np.arange(y0, y1, dtype=np.float32) + 0.5 - self.size / 2) / self.f
        X, Y = np.meshgrid(xs, ys)
        return X, Y

    def hit_plane(self, X, Y, w: float):
        """Intersect pixel rays with the plane offset w; returns (u, v, depth z)."""
        n, W0 = self.n, self.W0
        num = float(n @ W0 + w)
        den = n[0] * X + n[1] * Y + n[2]
        s = num / den
        Px, Py, Pz = s * X, s * Y, s
        u = (Px - W0[0]) * self.t[0] + (Pz - W0[2]) * self.t[2]
        v = Py
        return u.astype(np.float32), v.astype(np.float32), Pz.astype(np.float32)

    def shadow_H(self, w_occ: float, scale: float = 1.0) -> np.ndarray:
        """Homography mapping occluder-plane (u, v)*scale to the image position of
        its flash shadow on the wall plane (w = 0). Central projection from the
        flash between two planes is projective, so 4 correspondences fix it."""
        src = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * 0.6 / scale
        dst = []
        for u, v in src:
            Q = self.world(u * scale, v * scale, w_occ)
            d = Q - self.F
            lam = float(self.n @ (self.W0 - self.F)) / float(self.n @ d)
            P = self.F + lam * d
            dst.append(self.project(P))
        return homography(src, np.array(dst))

    def image_to_plane(self, w: float, scale: float = 1.0) -> np.ndarray:
        return np.linalg.inv(self.plane_H(w, scale))

    def solve_u(self, x_img: float, w: float) -> float:
        """u on plane w whose centre-line (v=0) projects to image column x_img."""
        lo, hi = -5.0, 5.0
        for _ in range(80):
            mid = (lo + hi) / 2
            if self.project(self.world(mid, 0.0, w))[0] < x_img:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    def depth_at(self, u, w):
        return float(self.world(u, 0.0, w)[2])


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    A = []
    for (x, y), (X, Y) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -X * x, -X * y, -X])
        A.append([0, 0, 0, x, y, 1, -Y * x, -Y * y, -Y])
    _, _, Vt = np.linalg.svd(np.array(A))
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


def skia_matrix(H: np.ndarray) -> skia.Matrix:
    H = H / H[2, 2]
    return skia.Matrix.MakeAll(*[float(x) for x in H.ravel()])


def apply_H(H: np.ndarray, x, y):
    d = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    return (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / d, (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / d


def coc_px(depth_m: float, focus_m: float, out_px: int = OUT_PX) -> float:
    """Circle-of-confusion diameter in output pixels (thin lens)."""
    f = FOCAL_MM / 1000
    c = (f * f / (APERTURE_N * (focus_m - f))) * abs(depth_m - focus_m) / depth_m
    return c * 1000 * out_px / CROP_MM
