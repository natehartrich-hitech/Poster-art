"""Geometry, typography and boolean plate separation for CARDIAC BEARS."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import skia

from . import typeset as ts
from .raster import mask, stroke_to_fill

W, H = 1600, 2400
MARGIN = 96          # type measure; hard safe margin audited at 48 px
FONTS = os.path.join(os.path.dirname(__file__), "..", "fonts")

# --- Stage 1 lock: paper + two spot inks (final printed sRGB targets) --------
PAPER = (240, 233, 218)
NAVY = (22, 30, 52)       # Bears navy #0B162A lifted off the 16 floor
ORANGE = (198, 60, 24)    # Bears orange #C83803, blue lifted off the floor

# --- Ball + heartbeat -----------------------------------------------------------
BALL_CENTER = (810.0, 780.0)
BALL_TILT = -15.4          # degrees, right tip up: a ball in flight
BALL_HALF_LEN = 766.0
BALL_HALF_WID = 430.0
TRACE_W = 22.0
R_SPIKE = 575.0            # R-wave height above the flat line (local px)
XOR_DEPTH = 0.549          # how far CARDIAC's cap height sinks into the ball.
# Tilt / centre / length / depth were chosen together by a search that
# maximises the worse of (smallest cut-letter piece / 8000 px) and (smallest
# orange counter island / 400 px), with >= 24 px clearance for uncut letters.
# Anton's R leg-notch and the A's needle counter make this window narrow.
STENCIL_MIN_GAP = 6.0      # acute wedges are plugged until this wide

# Manual optical kerning (fractions of cap height) — set by eye from the
# display-scale strip, guided by kerning.pair_report. Anton's GPOS has no
# entries for any of these pairs.
TITLE_TRACK = -0.006
TITLE_KERN = {
    "CA": -0.022,   # C's open mouth + A's diagonal admit too much light
    "AR": 0.000,
    "RD": +0.012,   # leg of R crowds the D stem
    "DI": +0.006,
    "IA": +0.004,
    "AC": -0.012,
    "BE": +0.004,
    "EA": -0.014,   # open E arms + A diagonal: the classic hole. Capped here —
                    # at -0.030 the E's lower arm nearly kisses the A's foot
    "RS": -0.010,
}


def font(name: str) -> ts.Font:
    return ts.Font(os.path.join(FONTS, name))


def ball_matrix() -> skia.Matrix:
    m = skia.Matrix()
    m.setRotate(BALL_TILT)
    m.postTranslate(*BALL_CENTER)
    return m


def football_local(a=BALL_HALF_LEN, w=BALL_HALF_WID, tip_half_angle=52.0,
                   tip_reach=0.30, shoulder=0.42, tip_round=26.0) -> skia.Path:
    """Prolate-spheroid silhouette from four cubics (local frame, axis on x).

    tip_half_angle sets how pointed the nose is; ``shoulder`` sets how far
    the full width carries toward the tips. The control polygon must stay
    convex (slopes falling monotonically from the tip) or the flanks pinch
    into a lemon/leaf shape."""
    t = tip_reach * a
    k = np.tan(np.deg2rad(tip_half_angle))
    s1 = (w - t * k) / (a * (1 - shoulder) - t)
    if not (k > s1 > 0):
        raise ValueError("football control polygon is not convex")
    p = skia.Path()
    p.moveTo(-a, 0)
    p.cubicTo(-a + t, -t * k, -shoulder * a, -w, 0, -w)
    p.cubicTo(shoulder * a, -w, a - t, -t * k, a, 0)
    p.cubicTo(a - t, t * k, shoulder * a, w, 0, w)
    p.cubicTo(-shoulder * a, w, -a + t, t * k, -a, 0)
    p.close()
    if tip_round > 0:
        paint = skia.Paint(PathEffect=skia.CornerPathEffect.Make(tip_round))
        rounded = skia.Path()
        paint.getFillPath(p, rounded)
        p = rounded
    return p


ECG_SHARP = [(92, 0), (104, 26), (134, -R_SPIKE), (166, 168), (188, 0)]


def wedge_plugs(points, width, min_gap=STENCIL_MIN_GAP, max_angle=30.0) -> skia.Path:
    """Fill the needle of background trapped inside acute stroke joins.

    At a vertex with interior angle theta the two stroke edges separate by
    2 L sin(theta/2) - width at distance L; we fill the triangle out to where
    that gap reaches ``min_gap`` so no stencil sliver is left behind."""
    plug = skia.Path()
    pts = np.array(points, float)
    for i in range(1, len(pts) - 1):
        v = pts[i]
        u1 = pts[i - 1] - v
        u2 = pts[i + 1] - v
        l1, l2 = np.linalg.norm(u1), np.linalg.norm(u2)
        u1, u2 = u1 / l1, u2 / l2
        theta = np.arccos(np.clip(u1 @ u2, -1, 1))
        if np.degrees(theta) > max_angle:
            continue
        L = (width + min_gap) / (2 * np.sin(theta / 2))
        L = min(L, 0.9 * l1, 0.9 * l2)
        a, b = v + L * u1, v + L * u2
        plug.moveTo(*v)
        plug.lineTo(*a)
        plug.lineTo(*b)
        plug.close()
    return plug


def ecg_local(R=R_SPIKE, x0=-1700.0, x1=1700.0) -> skia.Path:
    """One heartbeat in the ball's frame (y down; negative y is 'up')."""
    p = skia.Path()
    p.moveTo(x0, 0)
    p.lineTo(-12, 0)                       # flat line through the lace stitches
    p.cubicTo(4, 0, 10, -36, 26, -36)      # P wave
    p.cubicTo(42, -36, 48, 0, 64, 0)
    p.lineTo(92, 0)                        # PR segment
    p.lineTo(104, 26)                      # Q
    p.lineTo(134, -R)                      # R — pierces the ball's top edge
    p.lineTo(166, 168)                     # S
    p.lineTo(188, 0)                       # J point
    p.lineTo(236, -6)                      # ST segment
    p.cubicTo(272, -10, 300, -92, 334, -92)  # T wave
    p.cubicTo(370, -92, 394, -6, 436, 0)
    p.lineTo(x1, 0)
    return p


def stitches_local(n=7, x_start=-424.0, pitch=52.0, length=128.0, width=21.0) -> skia.Path:
    p = skia.Path()
    for i in range(n):
        x = x_start + i * pitch
        p.addRRect(skia.RRect.MakeRectXY(
            skia.Rect.MakeXYWH(x - width / 2, -length / 2, width, length),
            width / 2, width / 2))
    return ts.clean(p)


def transformed(p: skia.Path, m: skia.Matrix) -> skia.Path:
    out = skia.Path()
    p.transform(m, out)
    return out


def op(a, b, kind):
    r = skia.Op(a, b, kind)
    if r is None:
        raise RuntimeError(f"skia.Op failed: {kind}")
    return r


INTERSECT = skia.PathOp.kIntersect_PathOp
DIFF = skia.PathOp.kDifference_PathOp
UNION = skia.PathOp.kUnion_PathOp


@dataclass
class TextItem:
    name: str
    path: skia.Path
    kind: str            # "display" | "small"
    ink: str             # "navy" | "paper-on-orange"
    cap_px: float


@dataclass
class Scene:
    ball: skia.Path
    trace: skia.Path
    stitches: skia.Path
    title1: list
    title1_cap: float
    title1_baseline: float
    title2: list
    title2_cap: float
    texts: list = field(default_factory=list)
    rules: list = field(default_factory=list)
    band: skia.Path = None
    band_texts: list = field(default_factory=list)
    orange_solid: skia.Path = None
    navy_solid: skia.Path = None
    meta: dict = field(default_factory=dict)


# Billing block. Cast = Bears first string from the depth chart dated
# 11/17/2026 (offense, defense, special teams, in chart order); Caleb Williams
# keeps top billing. Crew credits other than the director are fictional.
CAST = [
    ("LAKEFRONT PICTURES", "N"), ("PRESENTS", "r"), ("A BEN JOHNSON FILM", "N"),
    ("CALEB WILLIAMS", "N"), ("\u201CCARDIAC BEARS\u201D", "N"),
    ("OFFENSE", "r"), ("ROME ODUNZE", "N"), ("THEO BENEDET", "N"), ("JOE THUNEY", "N"),
    ("GARRETT BRADBURY", "N"), ("JONAH JACKSON", "N"), ("DARNELL WRIGHT", "N"),
    ("COLSTON LOVELAND", "N"), ("KALIF RAYMOND", "N"), ("LUTHER BURDEN III", "N"),
    ("D\u2019ANDRE SWIFT", "N"),
    ("DEFENSE", "r"), ("AUSTIN BOOKER", "N"), ("GRADY JARRETT", "N"),
    ("JEFFERY SIMMONS", "N"), ("MONTEZ SWEAT", "N"), ("T.J. EDWARDS", "N"),
    ("DEVIN BUSH", "N"), ("DILLON THIENEMAN", "N"), ("CAM LEWIS", "N"),
    ("KYLER GORDON", "N"), ("TYRIQUE STEVENSON SR.", "N"), ("JAYLON JOHNSON", "N"),
    ("SPECIAL TEAMS", "r"), ("CAIRO SANTOS", "N"), ("TORY TAYLOR", "N"), ("SCOTT DALY", "N"),
]
CREW = [
    ("MUSIC BY", "r"), ("THE SOLDIER FIELD FAITHFUL", "N"),
    ("EDITED BY", "r"), ("THE TWO-MINUTE WARNING", "N"),
    ("COSTUMES", "r"), ("NAVY & ORANGE", "N"),
    ("STUNTS", "r"), ("OVERTIME", "N"),
    ("CASTING", "r"), ("THE DEPTH CHART", "N"),
    ("DIRECTED BY", "r"), ("BEN JOHNSON", "N"),
]
CREDIT_PARAGRAPHS = [(CAST, 3), (CREW, 1)]   # (segments, lines); crew gets its own line
CREDIT_NAME_CAP = 20.0
CREDIT_ROLE_RATIO = 0.6
CREDIT_LEAD = 1.7
CREDIT_GAP_TARGET = 1.9     # justified gap as a multiple of the natural gap
TRACK_FLEX = (-0.012, 0.05)  # per-line letterspacing range used to even the gaps


def _set_segment(text, kind, role_font, name_font, name_cap, role_ratio, baseline,
                 extra_track=0.0):
    f = name_font if kind == "N" else role_font
    cap = name_cap if kind == "N" else name_cap * role_ratio
    track = (0.02 if kind == "N" else 0.10) + extra_track * name_cap / cap
    return ts.set_line(f, text, cap, 0.0, baseline, tracking=track)


def break_credits(segments, widths, measure, natural_gap, n_lines,
                  target=CREDIT_GAP_TARGET, lo=1.0, hi=3.2):
    """Knuth-Plass-style DP: split ``segments`` into exactly ``n_lines``
    justified lines minimising squared deviation of each line's gap ratio from
    ``target``. A role word never ends a line (it introduces the next name)."""
    n = len(segments)
    INF = float("inf")
    cost = [[INF] * (n + 1) for _ in range(n_lines + 1)]
    back = [[-1] * (n + 1) for _ in range(n_lines + 1)]
    cost[0][0] = 0.0

    def line_cost(i, j):
        if j - i < 2 or segments[j - 1][1] == "r":
            return INF
        ratio = (measure - sum(widths[i:j])) / ((j - i - 1) * natural_gap)
        if not (lo <= ratio <= hi):
            return INF
        return (ratio - target) ** 2

    for k in range(1, n_lines + 1):
        for j in range(1, n + 1):
            for i in range(j):
                if cost[k - 1][i] == INF:
                    continue
                c = cost[k - 1][i] + line_cost(i, j)
                if c < cost[k][j]:
                    cost[k][j], back[k][j] = c, i
    if cost[n_lines][n] == INF:
        raise ValueError("credits cannot be justified into that many lines")
    breaks, j = [], n
    for k in range(n_lines, 0, -1):
        i = back[k][j]
        breaks.append((i, j))
        j = i
    return breaks[::-1]


def credit_block(paragraphs, role_font, name_font, name_cap, role_ratio, left, right,
                 first_baseline, lead, word_gap=0.42):
    """Justify every line to [left, right]. Slack is shared between the
    inter-credit gaps and a small per-line letterspacing change, so gaps land
    near CREDIT_GAP_TARGET on every line instead of swinging line to line."""
    natural_gap = word_gap * name_cap
    measure = right - left
    lines, ratios, tracks = [], [], []
    li = 0

    def setseg(seg, extra=0.0):
        return _set_segment(seg[0], seg[1], role_font, name_font, name_cap,
                            role_ratio, 0.0, extra)

    for segments, n_lines in paragraphs:
        widths = [ts.bounds_of(setseg(sg)).width() for sg in segments]
        for i, j in break_credits(segments, widths, measure, natural_gap, n_lines):
            segs = segments[i:j]
            n_gaps = j - i - 1
            n_letter_gaps = sum(len(t.replace(" ", "")) for t, _ in segs)
            slack = measure - sum(widths[i:j]) - n_gaps * CREDIT_GAP_TARGET * natural_gap
            extra = np.clip(slack / max(n_letter_gaps, 1) / name_cap, *TRACK_FLEX)
            shaped = [setseg(sg, extra) for sg in segs]
            wd = [ts.bounds_of(g).width() for g in shaped]
            gap = (measure - sum(wd)) / n_gaps
            x, base = left, first_baseline + li * lead
            glyphs = []
            for gl, wdt in zip(shaped, wd):
                b = ts.bounds_of(gl)
                for g in gl:
                    g.path.offset(x - b.left(), base)
                glyphs.extend(gl)
                x += wdt + gap
            lines.append(glyphs)
            ratios.append(round(gap / natural_gap, 2))
            tracks.append(round(float(extra), 4))
            li += 1
    return lines, ratios, tracks


def build(xor_depth: float = XOR_DEPTH) -> Scene:
    anton = font("Anton-Regular.ttf")
    osw6 = font("Oswald-w600.ttf")
    osw5 = font("Oswald-w500.ttf")
    osw3 = font("Oswald-w300.ttf")
    lg = font("LeagueGothic-Regular.ttf")

    M = ball_matrix()
    ball = ts.clean(transformed(football_local(), M))
    trace = stroke_to_fill(transformed(ecg_local(), M), TRACE_W)
    plugs = transformed(wedge_plugs(ECG_SHARP, TRACE_W), M)
    trace = ts.clean(op(trace, plugs, UNION))
    stitches = transformed(stitches_local(), M)

    left, right = float(MARGIN), float(W - MARGIN)

    # --- title: CARDIAC straddles the ball's lower edge ----------------------
    t1, cap1 = ts.fit_line(anton, "CARDIAC", left, right, 0.0, TITLE_TRACK,
                           TITLE_KERN, round_overshoot=0.02, optical_overhang=0.012)
    lowest = float(ball_bottom_profile(ball)[int(left):int(right)].max())
    title_cap_top = lowest - xor_depth * cap1
    base1 = title_cap_top + cap1
    for g in t1:
        g.path.offset(0, base1)
    gap12 = 0.085 * cap1
    t2, cap2 = ts.fit_line(anton, "BEARS", left, right, 0.0, TITLE_TRACK,
                           TITLE_KERN, round_overshoot=0.02, optical_overhang=0.012)
    base2 = base1 + gap12 + cap2
    for g in t2:
        g.path.offset(0, base2)

    sc = Scene(ball, trace, stitches, t1, cap1, base1, t2, cap2)

    # --- billing row (top) ---------------------------------------------------
    top_cap = 30.0
    top_base = 72.0 + top_cap
    star = ts.set_line(osw6, "CALEB WILLIAMS", top_cap, left, top_base, tracking=0.20)
    film = ts.set_line(osw5, "A BEN JOHNSON FILM", top_cap, 0.0, top_base, tracking=0.20)
    fb = ts.bounds_of(film)
    for g in film:
        g.path.offset(right - fb.right(), 0)
    sc.texts += [TextItem("billing_star", ts.line_path(star), "display", "navy", top_cap),
                 TextItem("billing_film", ts.line_path(film), "display", "navy", top_cap)]

    # --- orange band under BEARS: tagline + release knocked out to paper ----
    # The band is aligned to the tight ink bounds of BEARS; type inside it
    # obeys the poster's one rule (on orange, type is bare paper).
    b2 = ts.bounds_of(t2)
    band_top = base2 + 0.062 * cap2
    band_h = 88.0
    row_cap = 30.0
    row_base = band_top + (band_h + row_cap) / 2
    pad = 0.9 * row_cap
    tag = ts.set_line(osw6, "NO LEAD IS SAFE.", row_cap, b2.left() + pad, row_base, tracking=0.14)
    rel = ts.set_line(osw5, "IN THEATERS EVERY SUNDAY", row_cap, 0.0, row_base, tracking=0.14)
    rb = ts.bounds_of(rel)
    for g in rel:
        g.path.offset(b2.right() - pad - rb.right(), 0)
    band = skia.Path()
    band.addRect(skia.Rect(b2.left(), band_top, b2.right(), band_top + band_h))
    sc.band = band
    sc.band_texts = [TextItem("tagline", ts.line_path(tag), "display", "paper-on-orange", row_cap),
                     TextItem("release", ts.line_path(rel), "display", "paper-on-orange", row_cap)]
    sc.texts += sc.band_texts

    # --- billing block -------------------------------------------------------
    name_cap = CREDIT_NAME_CAP
    lead = name_cap * CREDIT_LEAD
    n_lines = sum(n for _, n in CREDIT_PARAGRAPHS)
    first_base = H - MARGIN - lead * (n_lines - 1)
    lines, ratios, tracks = credit_block(CREDIT_PARAGRAPHS, osw3, lg, name_cap,
                                         CREDIT_ROLE_RATIO, left, right, first_base, lead)
    sc.meta["credit_gap_ratio"] = ratios
    sc.meta["credit_line_tracking"] = tracks
    for i, gl in enumerate(lines):
        sc.texts.append(TextItem(f"credits_{i}", ts.line_path(gl), "small", "navy",
                                 name_cap * CREDIT_ROLE_RATIO))
    sc.meta["credit_name_cap"] = name_cap
    sc.meta["credit_role_cap"] = name_cap * CREDIT_ROLE_RATIO
    sc.meta["band_to_credits_gap"] = round(first_base - name_cap - (band_top + band_h), 1)

    # --- plates (Stage 4 booleans) -------------------------------------------
    t1_path = ts.line_path(t1)
    t2_path = ts.line_path(t2)
    knock = op(op(trace, stitches, UNION), t1_path, UNION)
    orange = op(ball, knock, DIFF)
    band_knock = op(sc.band_texts[0].path, sc.band_texts[1].path, UNION)
    sc.orange_solid = op(orange, op(sc.band, band_knock, DIFF), UNION)
    navy = op(trace, ball, DIFF)                      # trace escaping the ball
    navy = op(navy, op(t1_path, ball, DIFF), UNION)   # CARDIAC below the edge
    navy = op(navy, t2_path, UNION)
    for t in sc.texts:
        if t.ink == "navy":
            navy = op(navy, t.path, UNION)
    for r in sc.rules:
        navy = op(navy, r, UNION)
    sc.navy_solid = navy

    sc.texts.insert(0, TextItem("title_CARDIAC_navy", op(t1_path, ball, DIFF),
                                "display", "navy", cap1))
    sc.texts.insert(1, TextItem("title_CARDIAC_knockout", op(t1_path, ball, INTERSECT),
                                "display", "paper-on-orange", cap1))
    sc.texts.insert(2, TextItem("title_BEARS", t2_path, "display", "navy", cap2))
    sc.meta.update(title1_cap=cap1, title2_cap=cap2, base1=base1, base2=base2,
                   fonts=sorted(set(ts.LOADED_FONTS)))
    return sc


def ball_bottom_profile(ball: skia.Path) -> np.ndarray:
    m = mask(ball, W, H) > 0.5
    ys = np.arange(H)[:, None]
    low = np.where(m, ys, -1).max(axis=0)
    return low
