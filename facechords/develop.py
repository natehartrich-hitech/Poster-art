"""Stage 3 driver: layers -> DoF -> composite -> shake -> halation -> print -> grain."""
from __future__ import annotations

from . import optics
from .camera import coc_px

EXPOSURE = 2.05


def develop(S, focus_m: float, wall_m: float = 2.3, grain_seed=11, exposure=EXPOSURE):
    k_far = optics.disc_kernel(max(coc_px(1e6, focus_m), 1.0))
    k_wall = optics.disc_kernel(max(coc_px(wall_m, focus_m), 1.0))
    k_fix = optics.disc_kernel(max(coc_px(2.05, focus_m), 1.0))

    # far layer: sky, distant lights (ambient only)
    far = optics.conv(S["far"] + S["yard"], k_far)
    flies = optics.conv(S["flies"], optics.disc_kernel(max(coc_px(4.0, focus_m), 1.0)))
    far_a = far + flies

    # mid layer (wall, porch light), premultiplied by its coverage
    ma = S["mid_alpha"]
    mid_f = optics.conv(S["mid_f"], k_wall)
    mid_a = optics.conv(S["mid_a"], k_fix)
    ma_b = optics.conv(ma, k_wall)

    na = S["near_alpha"][..., None]
    flash = S["near_f"] + (1 - na) * mid_f
    amb = S["near_a"] + (1 - na) * (mid_a + (1 - ma_b[..., None]) * far_a)

    amb = optics.conv(amb, optics.shake_kernel(4.5))
    lin = (flash + amb) * optics.natural_vignette(flash.shape[:2])
    lin = optics.halation(lin * exposure)
    disp = optics.print_curve(lin)
    disp = optics.grain(disp, seed=grain_seed)
    return optics.soft_rails(disp), lin
