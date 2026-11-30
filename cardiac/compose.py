"""Geometry, typography and boolean plate separation for CARDIAC BEARS."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import skia

from . import typeset as ts
from .raster import mask, stroke_to_fill

W, H = 1600, 2400
MARGIN = 97.2       # type measure (tuned with the XOR geometry); safe margin audited at 48 px
FONTS = os.path.join(os.path.dirname(__file__), "..", "fonts")

# --- Stage 1 lock: paper + two spot inks (final printed sRGB targets) --------
PAPER = (240, 233, 218)
NAVY = (22, 30, 52)       # Bears navy #0B162A lifted off the 16 floor
ORANGE = (198, 60, 24)    # Bears orange #C83803, blue lifted off the floor

# --- Ball + heartbeat -----------------------------------------------------------
BALL_CENTER = (803.3, 809.0)   # centred: both tips ~105 px inside the trim
BALL_TILT = -11.64         # degrees, right tip up: a ball in flight
BALL_HALF_LEN = 706.3
BALL_HALF_WID = 460.0
TRACE_W = 22.0
LACE_LIFT = 54.0           # lace + heartbeat sit this far above the ball's axis
                           # (as a lace does in a 3/4 view); keeps >= 60 px of
                           # orange between the lace and CARDIAC's letter tops
R_SPIKE = 566.0            # R-wave height above the (lifted) flat line, local px
S_DEPTH = 120.0            # S-wave trough below the flat line (local px)
QRS_APEX = 24.0            # R-wave apex angle (deg). 22 px strokes overlap for
                           # w / (2 sin(apex/2)) below the apex: at 18 deg that
                           # is ~70 px, so the escaping peak read as a solid
                           # wedge; at 24 deg the peak shows as an inverted V.
SEAM_INSET = 72.0          # the trace stops this far inside the right tip
SEAM_INSET_LEFT = 152.0    # ...and this far inside the left tip, clear of the C
XOR_DEPTH = 0.726          # how far CARDIAC's cap height sinks into the ball.
# Tilt / centre / length / depth were chosen together by a search
# (geomcheck.score) maximising the worst normalised margin of: smallest cut
# letter piece / 8000 px, smallest orange counter island / 400 px, shallowest
# ball-edge/letter crossing / 24 deg (near-tangent crossings make a letter's
# edge read as lost), uncut-letter clearance / 24 px, letter-to-tip / 40 px —
# scored as the WORST case over +/-0.25 deg tilt, +/-4 px, +/-0.004 depth so
# the chosen point is not balanced on a corner where an angle flips 20->50 deg.
STENCIL_MIN_GAP = 6.0      # acute wedges are plugged until this wide

# Manual optical kerning (fractions of cap height) — set by eye from the
# display-scale strip, guided by kerning.pair_report. Anton's GPOS has no
# entries for any of these pairs.
TITLE_TRACK = -0.006       # BEARS
CARDIAC_TRACK = -0.0119    # CARDIAC; tuned with the ball geometry (see XOR_DEPTH)
TITLE_KERN = {
    "CA": -0.012,   # C's open mouth + A's diagonal admit light; more than this
                    # pinches the C terminal against the A's apex (13 px at -0.022)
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


def football_local(a=None, w=None, tip_half_angle=52.0,
                   tip_reach=0.30, shoulder=0.42, tip_round=26.0) -> skia.Path:
    """Prolate-spheroid silhouette from four cubics (local frame, axis on x).

    tip_half_angle sets how pointed the nose is; ``shoulder`` sets how far
    the full width carries toward the tips. The control polygon must stay
    convex (slopes falling monotonically from the tip) or the flanks pinch
    into a lemon/leaf shape."""
    a = BALL_HALF_LEN if a is None else a   # resolved at call time, not import
    w = BALL_HALF_WID if w is None else w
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


def qrs_points(R=None, apex=None):
    """Q, R, S, J vertices (ball frame) for an R wave whose two legs are
    symmetric about SCREEN vertical. In the ball's tilted frame a symmetric
    spike lands with one leg plumb after rotation and reads as a pennant, so
    the apex leans by the tilt and each leg is set at apex/2 from that axis."""
    R = R_SPIKE if R is None else R
    apex = QRS_APEX if apex is None else apex
    lean = np.deg2rad(-BALL_TILT)                 # screen-up, expressed in the ball frame
    up = np.array([np.sin(lean), -np.cos(lean)])
    r = np.array([150.0, 0.0]) + up * R / np.cos(lean)  # apex sits R above the flat line
    half = np.deg2rad(apex / 2)

    def leg(sign, y_end):
        c, s_ = np.cos(sign * half), np.sin(sign * half)
        d = -np.array([c * up[0] - s_ * up[1], s_ * up[0] + c * up[1]])  # down along the leg
        t = (y_end - r[1]) / d[1]
        return tuple(r + t * d)

    q = leg(-1.0, 26.0) if leg(-1.0, 26.0)[0] < r[0] else leg(1.0, 26.0)
    s_pt = leg(1.0, S_DEPTH) if leg(1.0, S_DEPTH)[0] > r[0] else leg(-1.0, S_DEPTH)
    j = (s_pt[0] + 24.0, 0.0)
    return q, tuple(r), s_pt, j


def ecg_sharp():
    q, r, s_, j = qrs_points()
    return [(q[0] - 12, 0.0), q, r, s_, j]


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


def ecg_local(x0=None, x1=None) -> skia.Path:
    """One heartbeat in the ball's frame (y down; negative y is 'up').

    The flat line runs through the lace stitches and stops SEAM_INSET short of
    both tips; only the R peak escapes the ball."""
    x0 = -(BALL_HALF_LEN - SEAM_INSET_LEFT) if x0 is None else x0
    x1 = (BALL_HALF_LEN - SEAM_INSET) if x1 is None else x1
    q, r, s_, j = qrs_points()
    p = skia.Path()
    p.moveTo(x0, 0)
    px = q[0] - 12 - 76                    # P wave sits just before the PR segment
    p.lineTo(px, 0)
    p.cubicTo(px + 16, 0, px + 22, -36, px + 38, -36)      # P wave
    p.cubicTo(px + 54, -36, px + 60, 0, px + 76, 0)
    p.lineTo(q[0] - 12, 0)                 # PR segment
    p.lineTo(*q)                           # Q
    p.lineTo(*r)                           # R — pierces the ball's top edge
    p.lineTo(*s_)                          # S
    p.lineTo(*j)                           # J point
    t0 = j[0] + 42
    p.lineTo(t0, -6)                       # ST segment
    p.cubicTo(t0 + 36, -10, t0 + 64, -92, t0 + 98, -92)    # T wave
    p.cubicTo(t0 + 134, -92, t0 + 158, -6, t0 + 200, 0)
    p.lineTo(x1, 0)
    return p


def stitches_local(n=7, x_start=-470.0, pitch=52.0, length=128.0, width=21.0) -> skia.Path:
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
    ("MUSIC BY", "r"), ("THE FAITHFUL", "N"),
    ("EDITED BY", "r"), ("THE TWO-MINUTE WARNING", "N"),
    ("CASTING BY", "r"), ("THE DEPTH CHART", "N"),
    ("WRITTEN BY", "r"), ("HAIL MARY", "N"),
    ("PRODUCED BY", "r"), ("THE FOURTH QUARTER", "N"),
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
    ML = ball_matrix()                   # lace frame: lifted off the ball's axis
    ML.preTranslate(0, -LACE_LIFT)
    # mitred joins keep the R peak and S trough sharp; ends stay round
    trace = stroke_to_fill(transformed(ecg_local(), ML), TRACE_W,
                           join=skia.Paint.kMiter_Join, miter=8.0)
    plugs = transformed(wedge_plugs(ecg_sharp(), TRACE_W), ML)
    trace = ts.clean(op(trace, plugs, UNION))
    # flat-cut the mitred R peak where it narrows to 3 px: a finer needle can't
    # be held by a stencil and rasterises as a detached speck. The peak's
    # bisector is screen-vertical, so the cut is a horizontal line on the sheet.
    half = np.deg2rad(QRS_APEX / 2)
    _, r_local, _, _ = qrs_points()
    apex_y = ML.mapXY(*r_local).y()
    tip_y = apex_y - (TRACE_W / 2) / np.sin(half)
    keep = skia.Path()
    keep.addRect(skia.Rect(-5000, tip_y + 1.5 / np.tan(half), 5000, 5000))
    trace = op(trace, keep, INTERSECT)
    stitches = transformed(stitches_local(), ML)

    left, right = float(MARGIN), float(W - MARGIN)

    # --- title: CARDIAC straddles the ball's lower edge ----------------------
    t1, cap1 = ts.fit_line(anton, "CARDIAC", left, right, 0.0, CARDIAC_TRACK,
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
    band_top = base2 + 0.02 * cap2 + 58.0      # 58 px below the S's overshoot
    band_h = 112.0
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
    first_base = band_top + band_h + 50.0 + name_cap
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


def ball_tips() -> list:
    m = ball_matrix()
    return [tuple(m.mapXY(-BALL_HALF_LEN, 0)), tuple(m.mapXY(BALL_HALF_LEN, 0))]


def ball_bottom_profile(ball: skia.Path) -> np.ndarray:
    m = mask(ball, W, H) > 0.5
    ys = np.arange(H)[:, None]
    low = np.where(m, ys, -1).max(axis=0)
    return low
