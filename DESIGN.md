# CARDIAC BEARS — art direction lock (Stage 1)

Fictional fan-made screen-print cinema poster. `1600 x 2400 px`, portrait, pure
Python, no image models, no raster assets. Every random generator is seeded.

## 1. Ground and paper stock

**Bare cotton rag paper**, warm unbleached white. Target 40–50 % of the sheet
left as untouched paper (measured per pixel by `audit.py`).

## 2. Spot-ink palette — two inks, Bears colours

| Ink | Brand reference | Printed target on paper (sRGB) |
|-----|-----------------|--------------------------------|
| Bears Navy   | `#0B162A` | `#18213A`-ish — lifted so every channel stays ≥ 16 |
| Bears Orange | `#C83803` | `#C63F1A`-ish — blue channel lifted off the floor |

Both inks are calibrated as Beer–Lambert optical densities against the paper,
so the printed result lands inside `[16, 246]` reflectance. The two inks never
overlap. The XOR design keeps bare paper between navy and orange, and the
halftone is knocked out around navy, so the separations need no trap. The
ball's lower arc is drawn by the orange screen between letters and by the
navy screen inside them, so it needs tight register (≤ 0.25 mm).

## 3. The one structural idea — "the edge of the ball flips polarity"

A giant orange football silhouette, built from pure cubic Béziers and tilted
in flight. Its lace is not a lace: it is an **ECG heartbeat trace**.

* The stitches and the heartbeat are knocked out of the orange as bare paper.
  The lace's cross-stitches sit on the flat line, so the stitched lace
  literally *becomes* the heartbeat. The R peak breaks through the top of the
  ball and turns navy where it escapes.
* The title word **CARDIAC** straddles the ball's lower edge and obeys the
  same rule: navy on paper below the edge, paper knocked out of orange above
  it. One boolean rule (XOR against the silhouette) drives both the trace and
  the title, so the type and the shape are a single object.
* Orange AM halftone pulse waves radiate from the ball's silhouette. They are
  iso-distance bands, tapered to nothing through a C2 quintic so no ring of
  dots is cut off hard, and knocked out around navy so navy never prints over
  dots.
* **BEARS** sits below as a solid navy anchor. An orange band aligned to its
  tight ink bounds carries the tagline and release line as paper knockouts —
  the same "on orange, type is paper" rule, and it pulls orange down the sheet
  to balance the ball.
* A justified billing block closes the sheet: the Bears' first string from the
  11/17/2026 depth chart, by unit, in chart order. No outlines, drop shadows,
  clip-art or team logos — the Bears marks are not reproduced; only the
  colours and names are.

## Type

* Title: Anton (OFL) — heavy condensed grotesque, survives boolean cuts.
* Billing / tagline: Oswald (OFL), static instances cut from the variable font.
* Credit block: League Gothic (OFL) names with Oswald Light role words.

All fonts live in `fonts/` with their OFL texts; nothing is read from the system.
