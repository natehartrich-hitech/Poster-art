#!/usr/bin/env python3
"""CARDIAC BEARS — deterministic 1600x2400 screen-print poster.

    python3 render.py            # render + audit, writes out/
    python3 render.py --fast     # skip the supersampled halftone (layout checks)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from PIL import Image
from scipy import ndimage

from cardiac import compose as C
from cardiac import typeset as ts
from cardiac.audit import run as audit
from cardiac.halftone import am_screen, quintic
from cardiac.ink import deposit, optical_density, to_uint8
from cardiac.kerning import pair_report, strip
from cardiac.raster import mask
from cardiac.substrate import flecks, paper_height, raking_light

SEED = 19_2025          # every generator derives from this
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

# pulse-wave halftone (orange screen)
RING_PERIOD = 12.0
RING_ANGLE = 15.0
RING_START = 24.0       # clear gutter between ball edge and first wave (px)
RING_LAMBDA = 52.0      # wave spacing
RING_REACH = 900.0      # envelope reaches zero here
RING_PEAK = 0.60        # max dot coverage
RING_DUTY = -0.10       # tri-wave threshold: <0 leaves a fine dot floor between waves
FADE_ABOVE_TITLE = (130.0, 18.0)   # waves die out between these heights above CARDIAC


def pulse_tone(sc: C.Scene, h: int, w: int):
    ball = mask(sc.ball, w, h) > 0.5
    dist = ndimage.distance_transform_edt(~ball).astype(np.float32)
    # soft clearing around the top billing only; the title zone is handled by
    # a deliberate horizontal fade, not a halo that traces letter contours
    text = np.zeros((h, w), bool)
    for t in sc.texts:
        if t.name.startswith("billing"):
            text |= mask(t.path, w, h) > 0.02
    keep = ndimage.distance_transform_edt(~text).astype(np.float32)
    # knock the screen out around navy artwork (the escaping R peak) so navy
    # never prints over orange dots; 14 px clear, then the dots grow back in
    navy_art = mask(C.op(sc.trace, sc.ball, C.DIFF), w, h) > 0.02
    navy_keep = ndimage.distance_transform_edt(~navy_art).astype(np.float32)
    title_top = sc.title1_baseline - sc.title1_cap
    f0, f1 = title_top - FADE_ABOVE_TITLE[0], title_top - FADE_ABOVE_TITLE[1]

    def tone(x, y):
        coords = np.stack([np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)])
        d = ndimage.map_coordinates(dist, coords, order=1, mode="nearest")
        k = ndimage.map_coordinates(keep, coords, order=1, mode="nearest")
        kn = ndimage.map_coordinates(navy_keep, coords, order=1, mode="nearest")
        s = d - RING_START
        phase = np.mod(s / RING_LAMBDA, 1.0)
        tri = 1.0 - np.abs(2.0 * phase - 1.0)            # 0 at band edges, 1 mid-band
        band = quintic((tri - RING_DUTY) / (1.0 - RING_DUTY))
        env = quintic(1.0 - s / (RING_REACH - RING_START)) ** 1.6 * (s > 0)
        env *= quintic(s / RING_LAMBDA)                    # first wave grows in
        clear = quintic((k - 26.0) / 80.0)                 # feathered clearing at billing
        clear *= quintic((kn - 14.0) / 46.0)               # knock-out around navy art
        vfade = quintic((f1 - y) / (f1 - f0))              # quiet above the title
        off = (x < -RING_PERIOD) | (x > w + RING_PERIOD) | (y < -RING_PERIOD) | (y > h + RING_PERIOD)
        return np.where(off, 0.0, RING_PEAK * band * env * clear * vfade)

    return tone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--name", default="cardiac_bears")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    sc = C.build()
    w, h = C.W, C.H
    orange = mask(sc.orange_solid, w, h)
    navy = mask(sc.navy_solid, w, h)
    if not args.fast:
        rings = am_screen(pulse_tone(sc, h, w), h, w, RING_PERIOD, RING_ANGLE)
        ball = mask(sc.ball, w, h)
        orange = np.maximum(orange, rings * (1.0 - ball))
    print(f"geometry+halftone {time.time() - t0:.1f}s")

    hgt = paper_height(h, w, SEED)
    light = raking_light(hgt)
    od_o = optical_density(C.ORANGE, C.PAPER)
    od_n = optical_density(C.NAVY, C.PAPER)
    pre, inked = deposit(C.PAPER, hgt, light, [(orange, od_o), (navy, od_n)], SEED + 1,
                         albedo=flecks(h, w, SEED + 2))
    img = to_uint8(pre)
    Image.fromarray(img).save(os.path.join(OUT, f"{args.name}.png"), optimize=True)
    print(f"render {time.time() - t0:.1f}s")

    # separations preview (what goes on each screen)
    o8 = (255 - orange * 255).astype(np.uint8)
    n8 = (255 - navy * 255).astype(np.uint8)
    Image.fromarray(np.concatenate([o8, n8], axis=1)).resize((w, h // 2)).save(
        os.path.join(OUT, "separations.png"))

    # 1:1 title crops and the kerning strip
    b1 = ts.bounds_of(sc.title1)
    b2 = ts.bounds_of(sc.title2)
    y0 = int(b1.top()) - 30
    y1 = int(b2.bottom()) + 30
    Image.fromarray(img[y0:y1, 0:w]).save(os.path.join(OUT, "crop_title_1to1.png"))
    strip([(sc.title1, pair_report(sc.title1, sc.title1_cap, sc.title1_baseline)),
           (sc.title2, pair_report(sc.title2, sc.title2_cap, sc.meta["base2"]))],
          os.path.join(OUT, "kerning_strip.png"))

    gates = audit(sc, img, inked, OUT)
    gates["_meta"] = {k: v for k, v in sc.meta.items() if k != "fonts"}
    gates["_meta"]["seed"] = SEED
    with open(os.path.join(OUT, "audit.json"), "w") as f:
        json.dump(gates, f, indent=2, default=float)
    for k, v in gates.items():
        if not k.startswith("_"):
            print(f"  [{'PASS' if v['pass'] else 'FAIL'}] {k}")
    print("ALL PASS" if gates["_all_pass"] else "GATES FAILED", f"({time.time() - t0:.1f}s)")
    return 0 if gates["_all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
