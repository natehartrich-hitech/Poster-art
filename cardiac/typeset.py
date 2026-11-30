"""Stage 3 — exact outlines: HarfBuzz shaping -> fontTools contours -> skia.Path.

Only fonts bundled in ``fonts/`` may be loaded; every load is recorded so the
audit can prove no system font was touched.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import skia
import uharfbuzz as hb
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont

FONT_DIR = os.path.realpath(os.path.join(os.path.dirname(__file__), "..", "fonts"))
LOADED_FONTS: list[str] = []


class SkiaPen(BasePen):
    """fontTools pen that writes font-unit contours into a skia.Path."""

    def __init__(self, glyphset):
        super().__init__(glyphset)
        self.path = skia.Path()

    def _moveTo(self, p):
        self.path.moveTo(*p)

    def _lineTo(self, p):
        self.path.lineTo(*p)

    def _curveToOne(self, p1, p2, p3):
        self.path.cubicTo(*p1, *p2, *p3)

    def _qCurveToOne(self, p1, p2):
        self.path.quadTo(*p1, *p2)

    def _closePath(self):
        self.path.close()

    def _endPath(self):
        pass


def clean(path: skia.Path) -> skia.Path:
    """Consistent non-zero winding. Both calls return new paths."""
    simple = skia.Simplify(path)
    if simple is None:
        raise RuntimeError("skia.Simplify failed")
    wound = skia.AsWinding(simple)
    return wound if wound is not None else simple


@dataclass
class Font:
    path: str
    tt: TTFont = field(init=False)
    hb_font: hb.Font = field(init=False)
    upem: int = field(init=False)
    cap_height: float = field(init=False)
    _cache: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        real = os.path.realpath(self.path)
        if os.path.dirname(real) != FONT_DIR:
            raise RuntimeError(f"font outside bundled fonts/: {real}")
        if not real.lower().endswith((".ttf", ".otf")):
            raise RuntimeError(f"not an OpenType font: {real}")
        LOADED_FONTS.append(real)
        self.tt = TTFont(real)
        blob = hb.Blob.from_file_path(real)
        face = hb.Face(blob)
        self.hb_font = hb.Font(face)
        self.upem = self.tt["head"].unitsPerEm
        self.glyph_order = self.tt.getGlyphOrder()
        self.glyphset = self.tt.getGlyphSet()
        # measure cap height from the flat-topped 'H' ink, not the OS/2 field
        self.cap_height = self.glyph_path_units("H").computeTightBounds().height()

    def glyph_path_units(self, name: str) -> skia.Path:
        if name not in self._cache:
            pen = SkiaPen(self.glyphset)
            self.glyphset[name].draw(pen)
            self._cache[name] = pen.path
        return skia.Path(self._cache[name])


@dataclass
class Glyph:
    char: str
    name: str
    path: skia.Path  # in poster pixel space, after placement

    @property
    def bounds(self) -> skia.Rect:
        return self.path.computeTightBounds()


ROUND = set("OCGQS")


def shape(font: Font, text: str, features=None):
    """Return [(glyph_name, cluster_char, x_advance, x_offset, y_offset)] in font units."""
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    feats = {"kern": True, "liga": False, "calt": True}
    if features:
        feats.update(features)
    hb.shape(font.hb_font, buf, feats)
    out = []
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        gid = info.codepoint  # after shaping, codepoint holds the glyph id
        out.append((font.glyph_order[gid], text[info.cluster], pos.x_advance,
                    pos.x_offset, pos.y_offset))
    return out


def native_kerning(font: Font, text: str) -> list[float]:
    """GPOS kern delta (font units) applied *after* each glyph, from HarfBuzz."""
    with_k = shape(font, text, {"kern": True})
    no_k = shape(font, text, {"kern": False})
    return [a[2] - b[2] for a, b in zip(with_k, no_k)]


def set_line(font: Font, text: str, size_px: float, x: float, baseline: float,
             tracking: float = 0.0, pair_adjust: dict | None = None,
             round_overshoot: float | None = None) -> list[Glyph]:
    """Shape and place a line. ``size_px`` is the CAP HEIGHT in pixels.

    tracking      — extra space per glyph as a fraction of cap height.
    pair_adjust   — manual optical kerning, {"LO": -0.01, ...} fractions of cap height.
    round_overshoot — if given, force round letters to overshoot cap height and
                      baseline by this fraction (e.g. 0.02) measured on ink.
    """
    s = size_px / font.cap_height
    shaped = shape(font, text)
    pair_adjust = pair_adjust or {}
    glyphs: list[Glyph] = []
    pen_x = 0.0
    for i, (name, ch, adv, xo, yo) in enumerate(shaped):
        units = font.glyph_path_units(name)
        if round_overshoot is not None and ch in ROUND:
            units = _force_overshoot(font, units, round_overshoot)
        m = skia.Matrix()
        m.setScale(s, -s)
        m.postTranslate(x + (pen_x + xo) * s, baseline - yo * s)
        p = skia.Path()
        units.transform(m, p)
        glyphs.append(Glyph(ch, name, clean(p)))
        pen_x += adv
        if i + 1 < len(shaped):
            pair = ch + shaped[i + 1][1]
            pen_x += (tracking + pair_adjust.get(pair, 0.0)) * font.cap_height
    return glyphs


def _force_overshoot(font: Font, units: skia.Path, target: float) -> skia.Path:
    """Scale a round glyph vertically about the cap midline so its ink overshoots
    the flat cap height and baseline by exactly ``target`` x cap height."""
    b = units.computeTightBounds()
    cap = font.cap_height
    want_h = cap * (1 + 2 * target)
    sy = want_h / b.height()
    mid = (b.top() + b.bottom()) / 2
    m = skia.Matrix()
    m.setScale(1.0, sy, 0.0, mid)
    out = skia.Path()
    units.transform(m, out)
    # recentre so overshoot is symmetric about [0, cap]
    nb = out.computeTightBounds()
    dy = (-target * cap) - nb.top()
    out.offset(0, dy)
    return out


def union(paths) -> skia.Path:
    acc = skia.Path()
    for p in paths:
        acc = skia.Op(acc, p, skia.PathOp.kUnion_PathOp)
    return acc


def line_path(glyphs: list[Glyph]) -> skia.Path:
    return union(g.path for g in glyphs)


def bounds_of(glyphs: list[Glyph]) -> skia.Rect:
    return line_path(glyphs).computeTightBounds()


def fit_line(font: Font, text: str, left: float, right: float, baseline: float,
             tracking=0.0, pair_adjust=None, round_overshoot=None,
             optical_overhang=0.0) -> tuple[list[Glyph], float]:
    """Set ``text`` so its TIGHT ink bounds span exactly [left, right].

    optical_overhang lets round letters at either end hang outside the
    measure by that fraction of cap height. Returns (glyphs, cap_px).
    """
    cap = 100.0
    for _ in range(6):
        gl = set_line(font, text, cap, 0.0, baseline, tracking, pair_adjust, round_overshoot)
        b = bounds_of(gl)
        ov_l = optical_overhang * cap if text[0] in ROUND else 0.0
        ov_r = optical_overhang * cap if text[-1] in ROUND else 0.0
        target = (right + ov_r) - (left - ov_l)
        cap *= target / b.width()
    gl = set_line(font, text, cap, 0.0, baseline, tracking, pair_adjust, round_overshoot)
    b = bounds_of(gl)
    ov_l = optical_overhang * cap if text[0] in ROUND else 0.0
    dx = (left - ov_l) - b.left()
    for g in gl:
        g.path.offset(dx, 0)
    return gl, cap
