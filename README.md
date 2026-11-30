# CARDIAC BEARS — a deterministic screen-print poster in pure Python

A fan-made cinema poster for a fictional film, *Cardiac Bears*, starring Caleb
Williams and the Chicago Bears' first string, directed by Ben Johnson. It is
rendered as a `1600 x 2400` print file using geometry, type outlines and
procedural paper only. No image models and no raster assets are used, and
every random generator is seeded.

![poster](out/cardiac_bears.png)

```bash
pip install -r requirements.txt
python3 render.py           # ~20 s: renders, audits, writes out/; exits 1 if any gate fails
```

## The idea

A tilted orange football whose lace is an **ECG heartbeat**. One boolean rule
drives the whole sheet: **on the ball, artwork becomes bare paper, and off it,
artwork is navy**.

* The trace and stitches are knocked out of the orange as paper. The R peak
  breaks through the top of the ball and turns navy as it escapes.
* The word **CARDIAC** straddles the ball's lower edge under the same rule:
  navy below the edge, paper cut out of orange above it.
* The orange band under **BEARS** carries the tagline the same way.
* Orange AM halftone pulse waves radiate from the silhouette.

Navy and orange never overlap: paper always sits between them, and the
halftone is knocked out around navy. So there is no overprint and nothing to
trap. One honest caveat: the ball's lower arc is drawn by the orange screen
between letters and by the navy screen inside them. A misregistered pull would
step the arc by the registration error, which stays under 1 px at this scale
for a ±0.25 mm register.

See [DESIGN.md](DESIGN.md) for the Stage 1 lock (stock, inks, structural idea).

## Pipeline (`cardiac/`)

| Stage | Module | What it does |
|---|---|---|
| 1 | `DESIGN.md`, `compose.py` | Paper + 2 calibrated spot inks; composition constants |
| 2 | `substrate.py`, `halftone.py` | Cotton-rag height field (multi-scale Gaussian noise + 9,000 stroked fibres) under raking light. Rotated AM circular-dot screen, tone sampled once per cell, 4×4 supersampled, C2 quintic taper so dots shrink to nothing |
| 3 | `typeset.py`, `kerning.py` | HarfBuzz shaping (glyph IDs from `info.codepoint`) → fontTools contours → `skia.Path`, `AsWinding(Simplify(p))`. Alignment to `computeTightBounds()`. Round letters forced to 2.0 % overshoot (Anton ships 0.91 %). GPOS kerning first, then EDT collision proof and optical-area diagnostics, then hand-set pair adjustments |
| 4 | `compose.py` | Plates built with exact `skia.Op` (difference / intersect / union). Acute stroke joins are plugged so no un-holdable stencil needles survive |
| 5 | `ink.py` | Subtractive Beer–Lambert layers `r_min + (R − r_min)·((1−c) + c·e^(−od·film))`. The film thins in paper valleys and carries silkscreen mesh tooth. A C1 toe/shoulder rolls the result into `[16, 246]` |
| 6 | `audit.py`, `geomcheck.py` | Automated gates (below) plus 1:1 crops, a thumbnail and a kerning strip for visual review. Two independent blind art-direction reviews followed; their findings drove the revisions above |

### Choosing the XOR geometry

Ball tilt, centre, length and cut depth were chosen together by a search
(`cardiac/geomcheck.py`). It maximises the worst normalised margin of five
constraints:

* the smallest cut letter piece against 8,000 px;
* the smallest orange counter island against 400 px;
* the shallowest angle at which the ball edge crosses a letter contour,
  against 24°. A near-tangent crossing thins the separating wedge until a
  letter's edge reads as lost;
* clearance of uncut letters from the ball, against 24 px;
* the distance from any letter to the ball's tips, against 40 px.

Each candidate is scored at its worst case over ±0.25° tilt, ±4 px and ±0.004
depth. Without that, an optimum can sit on a letter corner where one crossing
angle flips between 20° and 50°. Result: smallest crossing 46°, tips 98 px
clear, every cut piece above 8,000 px, and the smallest island 691 px.

The R peak is mitred at an 18° apex. At ~6° the two strokes fused into a
"skewer" above the ball. The mitre point is flat-cut where it narrows to 3 px,
and acute stroke joins are plugged until 6 px wide, so no detail is finer than
a stencil can hold.

### Billing block

The cast is the Bears' first string from the depth chart dated 11/17/2026,
grouped by unit in chart order. Lines are broken by a small Knuth–Plass-style
dynamic program, and a role word never ends a line. Each line then shares its
slack between word gaps and a ±few-% letterspacing change, so the gaps stay
even. Crew credits other than the director are jokes.

## Gates (`out/audit.json`)

| Gate | Threshold |
|---|---|
| Bundled fonts only | every font loaded from `fonts/`, OFL text present |
| Reflectance | all RGB in `[16, 246]` |
| Local WCAG contrast | ≥ 3.8:1 display, ≥ 4.5:1 small credits (median fg vs a local ring of background) |
| Text safe margin | ≥ 48 px for every text item |
| Collisions | title pairs ≥ 2 px apart (EDT); no text item touches another or the trace |
| Title : credit scale | ≥ 3.5 : 1 |
| Sliver shards | cut letter pieces ≥ 8,000 px; ball islands and trace pieces ≥ 400 px |
| XOR edge quality | ball/letter crossings ≥ 24°; letters ≥ 40 px from the tips; uncut letters ≥ 24 px from the ball |
| Untouched paper | 40–50 % |
| 160 px thumbnail | title contrast holds after downsampling |

## Outputs

* `out/cardiac_bears.png`: the poster
* `out/separations.png`: the orange and navy screens
* `out/thumb_160.png`, `out/crop_title_1to1.png`, `out/kerning_strip.png`: review views
* `out/audit.json`: every gate value

## Fonts and marks

Anton, Oswald (static instances cut from the variable font) and League Gothic
are all under the SIL Open Font License. Licence texts are in `fonts/`. No NFL
or Chicago Bears logos are reproduced; the poster uses only the team colours
and names.
