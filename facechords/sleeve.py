"""Stage 4 — type and the printed jacket.

Type is shaped by HarfBuzz from the bundled OFL fonts and drawn as exact
skia outlines. It is printed the way a sleeve prints white type over a
photograph: as a knockout, i.e. bare board showing through the process ink.
So the letters carry the board's tooth and its reflectance ceiling, and the
ink around them spreads slightly into the counters (dot gain).
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cardiac import typeset as ts  # noqa: E402  (shared HarfBuzz -> skia setter)

from .noise import fbm  # noqa: E402
from .optics import soft_rails  # noqa: E402
from .paths import raster  # noqa: E402

FONT_DIR = ts.FONT_DIR
BAND = "Face Chords"
TITLE = "Pants Pic is the Hardest Pic"
TITLE_LINES = ("Pants Pic is", "the Hardest Pic")
BOARD = np.array([236.0, 231.0, 217.0], np.float32)   # uncoated board, under the 242 ceiling

# type block in output px: lower-left, on the dark yard, inside a 96 px margin
MARGIN_L = 96
BASE_LAST = 2048 - 104
TITLE_CAP = 41.0
BAND_CAP = 25.0
LEAD = 1.32            # title baseline-to-baseline as a multiple of its x-height-ish body
GAP = 30.0             # band line to first title line, extra


def fonts():
    return dict(
        band=ts.Font(os.path.join(FONT_DIR, "InstrumentSans-w500.ttf")),
        title=ts.Font(os.path.join(FONT_DIR, "InstrumentSerif-Italic.ttf")),
    )


def set_type():
    F = fonts()
    items = []
    lead = TITLE_CAP * 1.62
    bases = [BASE_LAST - lead * (len(TITLE_LINES) - 1 - i) for i in range(len(TITLE_LINES))]
    for text, b in zip(TITLE_LINES, bases):
        gl = ts.set_line(F["title"], text, TITLE_CAP, 0.0, b, tracking=0.004)
        bb = ts.bounds_of(gl)
        for g in gl:
            g.path.offset(MARGIN_L - bb.left(), 0)
        items.append((f"title:{text}", ts.line_path(gl), TITLE_CAP))
    band_base = bases[0] - TITLE_CAP - GAP - 0.0
    gl = ts.set_line(F["band"], BAND.upper(), BAND_CAP, 0.0, band_base, tracking=0.16)
    bb = ts.bounds_of(gl)
    for g in gl:
        g.path.offset(MARGIN_L + 1.0 - bb.left(), 0)
    items.append(("band", ts.line_path(gl), BAND_CAP))
    return items


def board_tooth(h, w, seed=31):
    """Uncoated board: fibre mottle + fine tooth, as a reflectance factor."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mottle = fbm(seed, xx / 40.0, yy / 40.0, octaves=3)
    rng = np.random.default_rng(seed)
    tooth = ndimage.gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), 0.7)
    tooth /= tooth.std()
    return 1 + 0.006 * mottle + 0.010 * tooth


def print_sleeve(photo: np.ndarray, seed=31):
    """Photo (display-referred, float) -> printed jacket with knocked-out type."""
    h, w, _ = photo.shape
    items = set_type()
    cov = np.zeros((h, w), np.float32)
    for _, p, _ in items:
        cov = np.maximum(cov, raster(p, w, h))
    # dot gain: the process ink creeps ~0.35 px into the knockout, edges soften
    ink_spread = ndimage.gaussian_filter(cov, 0.55)
    knock = np.clip((ink_spread - 0.18) / 0.82, 0, 1)
    tooth = board_tooth(h, w, seed)
    # whole sheet sits on the same board: process ink absorbs a hair (slight
    # softening) and the board tooth shows through everywhere
    inked = ndimage.gaussian_filter(photo, (0.35, 0.35, 0))
    out = inked * tooth[..., None]
    paper = BOARD * tooth[..., None]
    out = out * (1 - knock[..., None]) + paper * knock[..., None]
    return soft_rails(out), cov, items
