# Poster art in pure Python

This repo holds two deterministic print pieces:

* **FACE CHORDS — *Pants Pic is the Hardest Pic*** — a 2048² album sleeve: a night flash snapshot of jeans on a clothesline. See [ALBUM.md](ALBUM.md); run `python3 render_album.py`.
* **CARDIAC BEARS** — a screen-print cinema poster, documented below.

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

* The trace and stitches are knocked out of the orange as paper. They sit a
  little above the ball's axis, the way a lace does in a 3/4 view. The R peak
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
for a ±0.25 mm register. Print orange first and register navy to it.

See [DESIGN.md](DESIGN.md) for the Stage 1 lock (stock, inks, structural idea).

## Pipeline (`cardiac/`)

| Stage | Module | What it does |
|---|---|---|
| 1 | `DESIGN.md`, `compose.py` | Paper + 2 calibrated spot inks; composition constants |
| 2 | `substrate.py`, `halftone.py` | Cotton-rag height field (multi-scale Gaussian noise + 9,000 stroked fibres) under raking light. Rotated AM circular-dot screen, tone sampled once per cell, 4×4 supersampled, C2 quintic taper so dots shrink to nothing |
| 3 | `typeset.py`, `kerning.py` | HarfBuzz shaping (glyph IDs from `info.codepoint`) → fontTools contours → `skia.Path`, `AsWinding(Simplify(p))`. Alignment to `computeTightBounds()`. Round letters forced to 2.0 % overshoot (Anton ships 0.91 %). GPOS kerning first, then EDT collision proof and optical-area diagnostics, then hand-set pair adjustments |
| 4 | `compose.py` | Plates built with exact `skia.Op` (difference / intersect / union). Acute stroke joins are plugged so no un-holdable stencil needles survive |
| 5 | `ink.py` | Subtractive Beer–Lambert layers `r_min + (R − r_min)·((1−c) + c·e^(−od·film))`. The film thins in paper valleys and carries silkscreen mesh tooth. A C1 toe/shoulder rolls the result into `[16, 246]` |
| 6 | `audit.py`, `geomcheck.py` | Automated gates (below) plus 1:1 crops, a thumbnail and a kerning strip for visual review. Independent blind art-direction reviews followed each revision; their findings drove the changes described below |

### Choosing the XOR geometry

The ball's tilt, centre, length and width, the cut depth, CARDIAC's tracking
and the type measure were all chosen together by a search
(`cardiac/geomcheck.py`). It maximises the worst normalised margin of these
constraints:

| Constraint | Floor | Final |
|---|---|---|
| smallest cut letter piece (the brief's heavy-letter rule) | 8,000 px | 8,030 px |
| smallest orange counter island | 400 px | 611 px |
| shallowest ball-edge / letter crossing | 24° | 45.5° |
| crossing to nearest outline corner or counter apex | 25 px | 39.7 px |
| arc to letter outline, away from crossings (no necks) | 16 px | 17.5 px |
| letter to ball tip | 36 px | 39.5 px |
| uncut letter to ball | 24 px | 29.8 px |
| ball tips inside the trim | 60 px | ~105 px |
| orange between the lace/heartbeat and CARDIAC | 60 px | 65 px |

These constraints came out of the blind art-direction reviews. The first
review caught edges reading as lost at near-tangent crossings. The second
caught the arc grazing a counter apex, passing 10 px from a corner, and
leaving a 12–14 px neck over the C's counter. I first set the arc and tip
floors at 18 px and 40 px. With the brief's 8,000 px shard rule held exactly,
the best stable geometry reaches 17.5 px and 39.5 px, so those two floors are
16 px and 36 px. The final point was checked to stay feasible under small
perturbations (±0.1° tilt, ±1 px, ±0.0015 depth), so it isn't balanced on a
corner where a metric flips.

The R peak has a 24° mitred apex whose legs are symmetric about the
**sheet's** vertical, not the ball's tilted axis. A spike symmetric in the
ball frame lands with one leg plumb and reads as a pennant. The mitre point is
flat-cut where it narrows to 3 px, and acute stroke joins are plugged until
6 px wide, so no detail is finer than a stencil can hold.

### Known trade-offs

A third blind review asked for two more composition refinements. Each is
reasonable on its own, but neither can be met together with the brief's
8,000 px shard rule:

* **Both ball tips exactly on the type measure.** The left tip sits about
  15 px inside the measure instead.
* **The final C either cut decisively or at least 80 px clear of the arc.**
  It clears the arc by 30 px, above the 24 px gate.

Three independent climbs with those constraints added topped out at a score
of 0.55–0.58 (1.0 means feasible). I kept the brief's rule and left these two
open.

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
| XOR edge quality | crossings ≥ 24° and ≥ 25 px from outline corners; arc ≥ 16 px from outlines away from crossings; letters ≥ 36 px from the tips; uncut letters ≥ 24 px from the ball |
| Lace clear of title | ≥ 60 px of orange between the lace/heartbeat knockouts and CARDIAC |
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
