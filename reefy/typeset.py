"""Stage 4 — HarfBuzz shaping -> fontTools outlines -> skia.Path.

Only fonts bundled in ``reefy/fonts/`` can be loaded, and every load is
recorded for the audit.
"""
from __future__ import annotations

import os

import skia
import uharfbuzz as hb
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont

FONT_DIR = os.path.realpath(os.path.join(os.path.dirname(__file__), "fonts"))
LOADED: list[str] = []


class _Pen(BasePen):
    def __init__(self, gs):
        super().__init__(gs)
        self.path = skia.Path()

    def _moveTo(self, p):
        self.path.moveTo(*p)

    def _lineTo(self, p):
        self.path.lineTo(*p)

    def _curveToOne(self, a, b, c):
        self.path.cubicTo(*a, *b, *c)

    def _qCurveToOne(self, a, b):
        self.path.quadTo(*a, *b)

    def _closePath(self):
        self.path.close()

    def _endPath(self):
        pass


class Font:
    def __init__(self, name: str):
        real = os.path.realpath(os.path.join(FONT_DIR, name))
        if os.path.dirname(real) != FONT_DIR or not real.endswith((".ttf", ".otf")):
            raise RuntimeError(f"font must be bundled in reefy/fonts: {real}")
        LOADED.append(real)
        self.tt = TTFont(real)
        self.hb = hb.Font(hb.Face(hb.Blob.from_file_path(real)))
        self.upem = self.tt["head"].unitsPerEm
        self.order = self.tt.getGlyphOrder()
        self.gs = self.tt.getGlyphSet()
        self._cache = {}
        self.cap = self.glyph(self.tt.getBestCmap()[ord("H")]).computeTightBounds().height()
        self.xh = self.glyph(self.tt.getBestCmap()[ord("x")]).computeTightBounds().height()

    def glyph(self, name_or_gid):
        name = self.order[name_or_gid] if isinstance(name_or_gid, int) else name_or_gid
        if name not in self._cache:
            pen = _Pen(self.gs)
            self.gs[name].draw(pen)
            self._cache[name] = pen.path
        return self._cache[name]

    def shape(self, text: str, size: float, tracking: float = 0.0, features=None):
        """Return (path in px with baseline at y=0, advance px). y points down."""
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self.hb, buf, features or {"kern": True, "liga": True})
        sc = size / self.upem
        out = skia.Path()
        x = 0.0
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            g = skia.Path(self.glyph(info.codepoint))
            m = skia.Matrix()
            m.setScale(sc, -sc)
            m.postTranslate(x + pos.x_offset * sc, -pos.y_offset * sc)
            g.transform(m)
            out.addPath(g)
            x += pos.x_advance * sc + tracking * size
        return out, x - tracking * size


def placed(path: skia.Path, x: float, y: float) -> skia.Path:
    p = skia.Path(path)
    p.offset(x, y)
    return p
