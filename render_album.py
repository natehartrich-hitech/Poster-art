#!/usr/bin/env python3
"""FACE CHORDS — "Pants Pic is the Hardest Pic". 2048 x 2048 album sleeve.

    python3 render_album.py           # full render (2x supersampled scene), audit, crops
    python3 render_album.py --ss 1    # quick look

Pure Python, deterministic: no image models, no photos, no raster templates.
Writes out_album/. Exits 1 if any gate fails.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from PIL import Image

from facechords import audit, scene, sleeve
from facechords.develop import develop

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_album")

# 1:1 review crops (x0, y0, x1, y1) in output px
CROPS = {
    "focal_waistband": (1040, 250, 1552, 762),
    "porch_light": (620, 330, 1004, 714),
    "knee_blowout": (1250, 1090, 1634, 1474),
    "wall_shadow_hem": (1180, 1500, 1692, 2012),
    "yard_night": (0, 560, 600, 1160),
    "type_block": (60, 1740, 572, 1984),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ss", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    S = scene.render(ss=args.ss)
    lay = S.pop("layout")
    S.pop("cam_out")
    print(f"scene {time.time() - t0:.0f}s")
    photo, lin = develop(S, lay.focus)
    printed, cov, items = sleeve.print_sleeve(photo)
    img = np.clip(np.round(printed), 0, 255).astype(np.uint8)
    Image.fromarray(img).save(os.path.join(OUT, "face_chords_pants_pic.png"))
    for name, (x0, y0, x1, y1) in CROPS.items():
        Image.fromarray(img[y0:y1, x0:x1]).save(os.path.join(OUT, f"crop_{name}.png"))
    for px in (300, 160):
        Image.fromarray(img).resize((px, px), Image.LANCZOS).save(os.path.join(OUT, f"thumb_{px}.png"))
    gates = audit.run(img, cov, items, CROPS, OUT)
    gates["_meta"] = dict(ss=args.ss, focus_m=lay.focus, seconds=round(time.time() - t0, 1))
    with open(os.path.join(OUT, "audit.json"), "w") as f:
        json.dump(gates, f, indent=2, default=float)
    for k, v in gates.items():
        if isinstance(v, dict) and "pass_" in v:
            print(f"  [{'PASS' if v['pass_'] else 'FAIL'}] {k}")
    print("ALL PASS" if gates["_all_pass"] else "GATES FAILED", f"({time.time() - t0:.0f}s)")
    return 0 if gates["_all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
