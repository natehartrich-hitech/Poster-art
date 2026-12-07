"""Camera, sun and planar-cutout geometry.

World frame: +X right, +Y up, +Z forward (away from the camera), metres.
The ground / sea surface is the plane Y = 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import skia

# ---------------------------------------------------------------- camera ----
CAM_H = 0.95                      # lens height above the sand (sitting)
PITCH = np.radians(3.0)           # tilted up
VFOV_F = 2780.0                   # focal length in px at 2048 px (≈ 41° field)
FOCUS_Z = 9.7                     # focused on the hammock

# ------------------------------------------------------------------- sun ----
SUN_EL = np.radians(9.0)
SUN_AZ = np.radians(-6.0)         # slightly left of the optical axis
SUN_DIR = np.array([np.cos(SUN_EL) * np.sin(SUN_AZ), np.sin(SUN_EL),
                    np.cos(SUN_EL) * np.cos(SUN_AZ)])
SUN_RADIUS = np.radians(0.78)     # drawn disc (a long-lens sun; ~1.5x real)


@dataclass(frozen=True)
class Camera:
    size: int                     # output pixels (square)

    @property
    def f(self) -> float:
        return VFOV_F * self.size / 2048.0

    @property
    def c(self) -> float:
        return self.size / 2.0

    # camera -> world rotation (pitch about +X, nose up)
    def rays(self, px: np.ndarray, py: np.ndarray):
        """Unit world directions through pixel centres (px, py may be grids)."""
        xc = (px - self.c) / self.f
        yc = -(py - self.c) / self.f
        zc = np.ones_like(xc)
        cp, sp = np.cos(PITCH), np.sin(PITCH)
        dy = yc * cp + zc * sp
        dz = -yc * sp + zc * cp
        n = np.sqrt(xc * xc + dy * dy + dz * dz)
        return xc / n, dy / n, dz / n

    def world_to_cam_matrix(self) -> np.ndarray:
        """3x4 homogeneous projection: [px*w, py*w, w] = P @ [X, Y, Z, 1]."""
        cp, sp = np.cos(PITCH), np.sin(PITCH)
        # world -> camera axes
        R = np.array([[1, 0, 0],
                      [0, cp, -sp],
                      [0, sp, cp]], float)
        t = -R @ np.array([0.0, CAM_H, 0.0])
        K = np.array([[self.f, 0, self.c],
                      [0, -self.f, self.c],
                      [0, 0, 1]], float)
        return K @ np.hstack([R, t[:, None]])

    def project(self, X: np.ndarray):
        P = self.world_to_cam_matrix()
        Xh = np.concatenate([X, np.ones(X.shape[:-1] + (1,))], -1)
        q = Xh @ P.T
        return q[..., 0] / q[..., 2], q[..., 1] / q[..., 2], q[..., 2]

    def project_dir(self, dx, dy, dz):
        """Screen position of a direction at infinity."""
        cp, sp = np.cos(PITCH), np.sin(PITCH)
        yc = dy * cp - dz * sp
        zc = dy * sp + dz * cp
        zc = np.where(np.abs(zc) < 1e-6, 1e-6, zc)
        return self.c + self.f * dx / zc, self.c - self.f * yc / zc

    @property
    def horizon_row(self) -> float:
        return self.c + self.f * np.tan(PITCH)

    def sun_screen(self):
        return self.project_dir(*SUN_DIR)


# ------------------------------------------------------ planar cut-outs ----
@dataclass(frozen=True)
class Plane:
    """A vertical plane holding a flat cut-out.

    Local coords (s, h) in metres: s runs horizontally along ``u`` from the
    ground point ``o``; h is height above the sand. Silhouettes are drawn as
    skia paths in local coords and mapped exactly onto the screen (a
    homography) and onto the sand along the sun's rays (an affine map).
    """
    o: tuple                      # ground point (x, z)
    u: tuple                      # horizontal unit direction (ux, uz)

    def basis(self) -> np.ndarray:
        """4x3 map (s, h, 1) -> homogeneous world point."""
        ox, oz = self.o
        ux, uz = self.u
        return np.array([[ux, 0, ox],
                         [0, 1, 0],
                         [uz, 0, oz],
                         [0, 0, 1]], float)

    def point(self, s, h):
        ox, oz = self.o
        ux, uz = self.u
        s = np.asarray(s, float)
        h = np.asarray(h, float)
        return np.stack([ox + s * ux, h, oz + s * uz], -1)

    def screen_matrix(self, cam: Camera) -> skia.Matrix:
        H = cam.world_to_cam_matrix() @ self.basis()
        H = H / H[2, 2]
        return skia.Matrix.MakeAll(*H.ravel().tolist())

    def shadow_matrix(self, ground_to_map: np.ndarray) -> skia.Matrix:
        """(s, h) -> shadow-map pixel, projecting along the sun onto Y = 0."""
        L = SUN_DIR
        B = self.basis()            # rows: X, Y, Z, 1
        # ground point g = X - Y * L / L_y  (only x and z kept)
        gx = B[0] - B[1] * L[0] / L[1]
        gz = B[2] - B[1] * L[2] / L[1]
        G = np.vstack([gx, gz, B[3]])
        M = ground_to_map @ G
        return skia.Matrix.MakeAll(*M.ravel().tolist())


def transformed(path: skia.Path, m: skia.Matrix) -> skia.Path:
    out = skia.Path(path)
    out.transform(m)
    return out
