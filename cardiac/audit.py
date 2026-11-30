"""Stage 6 — automated gates. Every gate reports a value and pass/fail."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image
from scipy import ndimage

from . import compose as C
from . import geomcheck
from . import typeset as ts
from .kerning import pair_report
from .raster import mask

SAFE = 48
HEAVY_SHARD = 8000
SHARD = 400


def rel_lum(rgb):
    c = np.asarray(rgb, np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]


def wcag(a, b):
    la, lb = rel_lum(a), rel_lum(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _components(m: np.ndarray):
    lab, n = ndimage.label(m > 0.5)
    if n == 0:
        return []
    return sorted(ndimage.sum(np.ones_like(lab), lab, range(1, n + 1)).astype(int).tolist())


def local_contrast(img, item_mask, others_mask, inner=1, ring=(3, 12)):
    core = ndimage.binary_erosion(item_mask > 0.98, iterations=inner)
    if core.sum() < 20:
        core = item_mask > 0.9
    near = ndimage.binary_dilation(item_mask > 0.02, iterations=ring[1])
    excl = ndimage.binary_dilation(item_mask > 0.02, iterations=ring[0])
    bg = near & ~excl & ~(others_mask > 0.02)
    fg_rgb = np.median(img[core], axis=0)
    bg_rgb = np.median(img[bg], axis=0)
    return wcag(fg_rgb, bg_rgb), fg_rgb.tolist(), bg_rgb.tolist()


def run(sc: C.Scene, img: np.ndarray, inked: np.ndarray, out_dir: str) -> dict:
    h, w = img.shape[:2]
    gates = {}

    # 1. bundled fonts only -----------------------------------------------------
    fonts = sorted(set(ts.LOADED_FONTS))
    lic = {f: any(n.startswith("OFL") for n in os.listdir(os.path.dirname(f))) for f in fonts}
    ok = all(os.path.dirname(f) == ts.FONT_DIR for f in fonts) and all(lic.values())
    gates["bundled_fonts_only"] = {"pass": ok, "fonts": [os.path.basename(f) for f in fonts]}

    # 2. reflectance bounds -------------------------------------------------------
    lo, hi = int(img.min()), int(img.max())
    gates["reflectance_16_246"] = {"pass": lo >= 16 and hi <= 246, "min": lo, "max": hi}

    # 3/4. contrast + margins per text item ----------------------------------------
    masks = {t.name: mask(t.path, w, h) for t in sc.texts}
    all_text = np.clip(sum(masks.values()), 0, 1)
    contrast, margins = {}, {}
    for t in sc.texts:
        m = masks[t.name]
        others = np.clip(all_text - m, 0, 1)
        ratio, fg, bg = local_contrast(img, m, others)
        need = 3.8 if t.kind == "display" else 4.5
        contrast[t.name] = {"ratio": round(ratio, 2), "need": need, "pass": ratio >= need,
                            "fg": [round(v) for v in fg], "bg": [round(v) for v in bg]}
        b = t.path.computeTightBounds()
        d = min(b.left(), b.top(), w - b.right(), h - b.bottom())
        margins[t.name] = {"min_px": round(float(d), 1), "pass": d >= SAFE}
    gates["wcag_local_contrast"] = {"pass": all(v["pass"] for v in contrast.values()),
                                    "items": contrast}
    gates["text_safe_margin_48"] = {"pass": all(v["pass"] for v in margins.values()),
                                    "items": margins}

    # 5. collisions ----------------------------------------------------------------
    kern = {}
    for label, glyphs, cap, base in [("CARDIAC", sc.title1, sc.title1_cap, sc.title1_baseline),
                                     ("BEARS", sc.title2, sc.title2_cap, sc.meta["base2"])]:
        kern[label] = pair_report(glyphs, cap, base)
    # a near-kiss is a visual tangency even without overlap: require a gap of
    # at least 1.5 % of cap height between neighbouring title glyphs
    min_gap = {"CARDIAC": max(2.0, 0.015 * sc.title1_cap),
               "BEARS": max(2.0, 0.015 * sc.title2_cap)}
    glyph_ok = all(p["overlap_px"] == 0 and p["min_gap_px"] >= min_gap[k]
                   for k, rep in kern.items() for p in rep)
    # text items must not touch each other or the navy trace
    trace_out = mask(C.op(sc.trace, sc.ball, C.DIFF), w, h)
    item_hits = []
    names = [t.name for t in sc.texts]
    grown = {n: ndimage.binary_dilation(masks[n] > 0.5, iterations=2) for n in names}
    for i, a in enumerate(names):
        if (grown[a] & (trace_out > 0.5)).any():
            item_hits.append([a, "trace"])
        for b in names[i + 1:]:
            if {a, b} == {"title_CARDIAC_navy", "title_CARDIAC_knockout"}:
                continue  # one word split by design along the ball edge
            if (grown[a] & (masks[b] > 0.5)).any():
                item_hits.append([a, b])
    gates["zero_unintended_collisions"] = {"pass": glyph_ok and not item_hits,
                                           "title_pairs": kern, "min_gap_required_px": min_gap,
                                           "item_hits": item_hits}

    # 6. title-to-credit scale --------------------------------------------------------
    title_cap = min(sc.title1_cap, sc.title2_cap)
    credit_cap = sc.meta["credit_name_cap"]
    r = title_cap / credit_cap
    gates["title_to_credit_scale"] = {"pass": r >= 3.5, "ratio": round(r, 2),
                                      "vs_role_words": round(title_cap / sc.meta["credit_role_cap"], 2)}

    # 7. shards from boolean cuts ---------------------------------------------------
    t1 = ts.line_path(sc.title1)
    pieces = {
        "CARDIAC_navy": (_components(mask(C.op(t1, sc.ball, C.DIFF), w, h)), HEAVY_SHARD),
        "CARDIAC_knockout": (_components(mask(C.op(t1, sc.ball, C.INTERSECT), w, h)), HEAVY_SHARD),
        # islands the ball/trace/title cuts leave in the orange ball. The band's
        # knocked-out tagline has letter counters by design (the typeface's own
        # shapes, not cut slivers), so the band is reported, not gated.
        "orange_islands_in_ball": (_components(mask(C.op(sc.orange_solid, sc.ball, C.INTERSECT), w, h)), SHARD),
        "trace_navy": (_components(trace_out), SHARD),
    }
    shard = {k: {"areas": v, "min": min(v) if v else None, "need": need,
                 "pass": (min(v) >= need) if v else True} for k, (v, need) in pieces.items()}
    if sc.band is not None:
        band_parts = _components(mask(C.op(sc.orange_solid, sc.band, C.INTERSECT), w, h))
        shard["band_type_counters_info"] = {"areas": band_parts, "pass": True,
                                            "note": "letter counters of knocked-out tagline; not gated"}
    st = mask(sc.stitches, w, h) > 0.5
    ball_m = mask(sc.ball, w, h) > 0.5
    shard["stitches_inside_ball"] = {"pass": bool((st & ~ball_m).sum() == 0)}
    gates["no_sliver_shards"] = {"pass": all(v["pass"] for v in shard.values()), "items": shard}

    # 7b. XOR edge quality: no near-tangent crossings, letters clear of tips
    xm = geomcheck.xor_metrics(sc.ball, [g.path for g in sc.title1], C.ball_tips(), w, h)
    gates["xor_edge_quality"] = {
        "pass": geomcheck.score(xm) >= 1.0,
        "min_cross_angle_deg": xm["min_cross_angle"], "need_angle": 24.0,
        "crossing_to_corner_px": xm["corner_clearance"], "need_corner": geomcheck.CORNER_MIN,
        "arc_to_outline_px": xm["arc_clearance"], "need_arc": geomcheck.ARC_MIN,
        "tip_clearance_px": xm["tip_clearance"], "need_tip": geomcheck.TIP_MIN,
        "uncut_letter_clearance_px": round(xm["uncut_clearance"], 1),
        "search_score": round(geomcheck.score(xm), 3)}

    # 7c. the lace/heartbeat knockouts keep a band of orange off the title
    lace = mask(C.op(C.op(sc.trace, sc.stitches, C.UNION), sc.ball, C.INTERSECT), w, h) > 0.5
    title_ko = mask(C.op(t1, sc.ball, C.INTERSECT), w, h) > 0.5
    gap = float(ndimage.distance_transform_edt(~lace)[title_ko].min()) if title_ko.any() else 999.0
    gates["lace_clear_of_title"] = {"pass": gap >= 60.0, "min_orange_px": round(gap, 1), "need": 60.0}

    # 8. untouched paper ------------------------------------------------------------
    white = float((inked < 0.01).mean())
    gates["untouched_paper_40_50"] = {"pass": 0.40 <= white <= 0.50, "fraction": round(white, 4)}

    # 9. 160 px thumbnail -------------------------------------------------------------
    th_h = 160
    th_w = round(w * th_h / h)
    thumb = Image.fromarray(img).resize((th_w, th_h), Image.LANCZOS)
    thumb.save(os.path.join(out_dir, "thumb_160.png"))
    ta = np.asarray(thumb).astype(np.float64)
    thumb_items = {}
    for name in ["title_CARDIAC_navy", "title_CARDIAC_knockout", "title_BEARS"]:
        mt = np.asarray(Image.fromarray((masks[name] * 255).astype(np.uint8))
                        .resize((th_w, th_h), Image.BOX)) / 255.0
        core = mt > 0.9
        near = ndimage.binary_dilation(mt > 0.05, iterations=3) & ~ndimage.binary_dilation(mt > 0.05, iterations=1)
        allt = np.asarray(Image.fromarray((all_text * 255).astype(np.uint8))
                          .resize((th_w, th_h), Image.BOX)) / 255.0
        near &= allt < 0.05
        if core.sum() == 0 or near.sum() == 0:
            thumb_items[name] = {"pass": False, "reason": "no core pixels"}
            continue
        ratio = wcag(np.median(ta[core], axis=0), np.median(ta[near], axis=0))
        thumb_items[name] = {"ratio": round(ratio, 2), "pass": ratio >= 3.0}
    # ball silhouette vs paper at thumbnail scale
    gates["thumbnail_160_contrast"] = {"pass": all(v["pass"] for v in thumb_items.values()),
                                       "items": thumb_items}

    gates["_all_pass"] = all(v["pass"] for k, v in gates.items() if not k.startswith("_"))
    return gates
