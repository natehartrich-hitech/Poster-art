"""Diagnostic plots (matplotlib, Agg). Neutral labels only: S1-S4 and voice names."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.colors import LinearSegmentedColormap   # noqa: E402
import numpy as np                                  # noqa: E402
from scipy import signal                            # noqa: E402

from . import analysis as A                          # noqa: E402
from . import config as C                            # noqa: E402
from . import master as M                            # noqa: E402

# reference palette (light mode): categorical slots 1-3, chrome, blue sequential ramp
VOICE_COLOR = {"bars": "#257de0", "pad": "#f47230", "bass": "#00b894"}
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "font.family": "DejaVu Sans",
})


def _sections_axes(ax, sections, label=True, y=1.0):
    for k, (a, b) in sections.items():
        t0 = C.gen_sample(a) / C.FS
        ax.axvline(t0, color=INK2, lw=0.7, alpha=0.6)
        if label:
            t1 = C.gen_sample(b) / C.FS
            ax.text((t0 + t1) / 2, y, k, transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=8, color=INK2)


def spectrogram(y, sections, path):
    m = y.mean(axis=0)
    f, t, S = signal.stft(m, fs=C.FS, window="hann", nperseg=4096, noverlap=4096 - 1024,
                          boundary=None, padded=False)
    P = 20 * np.log10(np.abs(S) * 2 + 1e-12)
    top = P.max()
    keep = (f >= 25) & (f <= 20000)
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=150)
    im = ax.pcolormesh(t, f[keep], P[keep], cmap=SEQ, vmin=top - 90, vmax=top,
                       shading="auto", rasterized=True)
    ax.set_yscale("log")
    ax.set_ylim(25, 20000)
    ax.set_yticks([31.25, 62.5, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])
    ax.set_yticklabels(["31", "63", "125", "250", "500", "1k", "2k", "4k", "8k", "16k"])
    ax.grid(False)
    _sections_axes(ax, sections)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("frequency (Hz, log)")
    ax.set_title("Spectrogram of the master (mid channel), 4096-pt Hann, 90 dB range", pad=16)
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("dB re. maximum", color=INK2)
    cb.outline.set_edgecolor(AXIS)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def piano_roll(notes, sections, path):
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.5), dpi=150, sharex=True,
                             gridspec_kw={"height_ratios": [1.25, 1.0, 0.7]})
    for ax, v in zip(axes, ("bars", "pad", "bass")):
        vn = [n for n in notes if n.voice == v]
        hz = sorted({n.hz for n in vn})
        for n in vn:
            t0, t1 = n.on / C.FS, n.off / C.FS
            ax.plot([t0, t1], [n.hz, n.hz], color=VOICE_COLOR[v], lw=2.6,
                    solid_capstyle="round", alpha=0.35 + 0.65 * n.vel)
        ax.set_yscale("log")
        ax.set_yticks(hz)
        ax.set_yticklabels([f"{h:.1f}" for h in hz], fontsize=6.5)
        ax.minorticks_off()
        ax.set_ylim(min(hz) / 1.08, max(hz) * 1.08)
        ax.set_ylabel("Hz")
        ax.set_title(f"{v}  ({len(vn)} notes; opacity = velocity)", loc="left", fontsize=9.5,
                     pad=16 if v == "bars" else 6)
        _sections_axes(ax, sections, label=(v == "bars"), y=1.005)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Piano roll by voice (each line is one note, onset to release)",
                 color=INK, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def loudness(y, sections, path):
    tm, lm = M.loudness_curve(y, 0.4)
    ts, ls = M.loudness_curve(y, 3.0)
    fig, ax = plt.subplots(figsize=(12, 4.2), dpi=150)
    ax.plot(tm, lm, color="#84b9f3", lw=0.8, label="momentary (0.4 s)")
    ax.plot(ts, ls, color="#1757ac", lw=2.0, label="short-term (3 s)")
    for k, (a, b) in sections.items():
        s0, s1 = C.gen_sample(a), C.gen_sample(b)
        L = M.integrated_loudness(y[:, s0:s1])
        ax.plot([s0 / C.FS, s1 / C.FS], [L, L], color=INK, lw=2.0, solid_capstyle="butt",
                label="section integrated" if k == "S1" else None)
        ax.text((s0 + s1) / 2 / C.FS, L + 0.8, f"{L:.1f}", ha="center", va="bottom",
                fontsize=8, color=INK, bbox=dict(boxstyle="square,pad=0.15", fc=SURF, ec="none"))
    full = M.integrated_loudness(y)
    ax.axhline(full, color=INK2, lw=0.8)
    ax.text(y.shape[1] / C.FS, full + 0.4, f"programme {full:.1f} LUFS", ha="right",
            va="bottom", fontsize=8, color=INK2)
    _sections_axes(ax, sections)
    ax.set_ylim(-45, -5)
    ax.set_xlim(0, y.shape[1] / C.FS)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("loudness (LUFS, BS.1770)")
    ax.set_title("Loudness by section", pad=16)
    ax.legend(loc="lower left", ncol=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def roughness(rough, sections, path):
    beat = A.per_beat(rough["gen_dry"])
    bar = A.per_bar(rough["gen_dry"])
    scale = beat.max()
    tb = np.array([C.gen_sample(C.BEAT_GENS * i) for i in range(len(beat))]) / C.FS
    tbar = np.array([C.gen_sample(C.BAR_GENS * i) for i in range(len(bar) + 1)]) / C.FS
    plan = np.append(rough["plan"], rough["plan"][-1])
    fig, ax = plt.subplots(figsize=(12, 4.6), dpi=150)
    ax.step(tb, beat / scale, where="post", color="#84b9f3", lw=1.0,
            label="measured per beat (dry mix)")
    ax.step(tbar, np.append(bar, bar[-1]) / scale, where="post", color="#1757ac", lw=2.0,
            label="measured per bar")
    ax.step(tbar, plan, where="post", color=VOICE_COLOR["pad"], lw=2.0, label="planned tension")
    for k, (a, b) in sections.items():
        v = rough["gen_dry"][a:b].mean() / scale
        t0, t1 = C.gen_sample(a) / C.FS, C.gen_sample(b) / C.FS
        ax.text((t0 + t1) / 2, 1.09, f"{k}   mean {v:.2f}", ha="center", va="bottom",
                fontsize=8, color=INK)
    _sections_axes(ax, sections, label=False)
    ax.set_ylim(0, 1.2)
    ax.set_xlim(0, C.gen_sample(C.N_GENS) / C.FS)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("roughness / max beat  |  plan (0-1)")
    ax.set_title("Sensory roughness (Bark-domain Plomp-Levelt) against the planned tension")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def all_plots(data: dict, outdir: str) -> list[str]:
    os.makedirs(outdir, exist_ok=True)
    paths = {k: os.path.join(outdir, k + ".png")
             for k in ("spectrogram", "piano_roll", "loudness", "roughness")}
    spectrogram(data["y"], data["sections"], paths["spectrogram"])
    piano_roll(data["notes"], data["sections"], paths["piano_roll"])
    loudness(data["y"], data["sections"], paths["loudness"])
    roughness(data["rough"], data["sections"], paths["roughness"])
    return list(paths.values())
