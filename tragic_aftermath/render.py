#!/usr/bin/env python3
"""Tragic Aftermath -- render, audit and plot.

    python render.py              # render + audit (with determinism re-renders) + plots
    python render.py render       # write out/tragic_aftermath.wav only
    python render.py audit        # gates on the existing file -> out/report.json
    python render.py audit --fast # skip the two determinism re-renders
    python render.py plots        # gates (fast) + plots into out/plots/
    python render.py encode       # out/tragic_aftermath.flac (lossless) + .mp3 (VBR, best quality)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from ta import deliver, gates, pipeline, plots   # noqa: E402

OUT = os.path.join(ROOT, "out")
WAV = os.path.join(OUT, "tragic_aftermath.wav")
REPORT = os.path.join(OUT, "report.json")
PLOTS = os.path.join(OUT, "plots")
FLAC = os.path.join(OUT, "tragic_aftermath.flac")
MP3 = os.path.join(OUT, "tragic_aftermath.mp3")


def do_render() -> None:
    os.makedirs(OUT, exist_ok=True)
    t = time.time()
    r = pipeline.render(WAV)
    print(f"rendered {os.path.relpath(WAV, ROOT)} in {time.time() - t:.1f} s; "
          f"sha256 {gates.file_sha256(WAV)}")
    print(f"  master: pre-gain {r['master_info']['pre_gain_db']:.2f} dB, "
          f"max limiter reduction {r['master_info']['max_gain_reduction_db']:.2f} dB")


def do_encode() -> bool:
    r = deliver.encode(WAV, FLAC, MP3)
    f, m = r["flac"], r["mp3"]
    print(f"  {os.path.relpath(FLAC, ROOT)}: {f['bytes'] / 1e6:.1f} MB, "
          f"bit-identical to the WAV: {f['bit_identical_to_wav']}")
    print(f"  {os.path.relpath(MP3, ROOT)}: {m['bytes'] / 1e6:.1f} MB, VBR mean {m['mean_kbps']:.0f} kbps, "
          f"decoded {m['decoded_true_peak_dbtp']:.2f} dBTP / {m['decoded_lufs']:.2f} LUFS")
    print(f"encodes {'PASS' if r['pass'] else 'FAIL'}")
    return r["pass"]


def do_audit(fast: bool, make_plots: bool) -> bool:
    t = time.time()
    report, data = gates.run(WAV, check_determinism=not fast)
    with open(REPORT, "w") as f:
        json.dump(report, f, indent=1)
    width = max(len(k) for k in report["gates"])
    for k, g in report["gates"].items():
        v = g["value"]
        v = json.dumps(v) if not isinstance(v, str) else v[:16]
        tag = {True: "PASS", False: "FAIL", None: "SKIP"}[g["pass"]]
        print(f"  {tag}  {k:<{width}}  {v[:60]:<60}  {g['limit']}")
    verdict = "PASS" if report["all_pass"] else ("INCOMPLETE" if report["complete"] is False
                                                  and not any(g["pass"] is False for g in
                                                              report["gates"].values()) else "FAIL")
    print(f"all gates {verdict}  "
          f"({time.time() - t:.0f} s) -> {os.path.relpath(REPORT, ROOT)}")
    if make_plots:
        for p in plots.all_plots(data, PLOTS):
            print("  plot", os.path.relpath(p, ROOT))
    return not any(g["pass"] is False for g in report["gates"].values())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", nargs="?", default="all", choices=("all", "render", "audit", "plots", "encode"))
    ap.add_argument("--fast", action="store_true", help="skip the determinism re-renders")
    a = ap.parse_args()
    if a.command in ("all", "render"):
        do_render()
    if a.command == "render":
        return 0
    if a.command == "encode":
        return 0 if do_encode() else 1
    ok = do_audit(fast=a.fast or a.command == "plots", make_plots=a.command in ("all", "plots"))
    if a.command == "all":
        ok = do_encode() and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
