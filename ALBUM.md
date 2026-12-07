# FACE CHORDS — *Pants Pic is the Hardest Pic*

A 2048 × 2048 album sleeve for a 2020s Americana record that is rootsy, soulful
and indie-rock leaning. It is synthesized in pure Python from geometry,
procedural texture and bundled OFL fonts. It uses no image models, no photos
and no raster templates, and every generator is seeded.

![sleeve](out_album/face_chords_pants_pic.png)

```bash
pip install -r requirements.txt
python3 render_album.py          # ~3 min: 2x supersampled scene, optics, type, audit
python3 render_album.py --ss 1   # quicker look
```

## Stage 1 — the lock

| Choice | Decision |
|---|---|
| Image | A night snapshot on a compact 35 mm point-and-shoot (28 mm, f/3.5). The on-camera flash fires with the shutter dragged: someone stepped out the back door to photograph a pair of jeans on the line, because selling or showing off a pair of pants is, famously, the hardest pic. |
| Subject | Worn jeans pinned at the waistband on a braided cotton line, 0.5 m off a cream clapboard wall, hems down the way laundry actually hangs. They have a blown-out right knee with bridging weft threads and roped, slightly uneven hems. They also carry whiskers, thigh and knee fades, and copper rivets. |
| Light | Hard on-camera flash up-left of the lens throws a crisp offset shadow of the jeans and clothesline down-right onto the siding. A 60 W jelly-jar porch light gives a warm pool, long lap shadows and the scallop its cast base throws upward. The ambient exposure carries 4.5 px of hand shake while the flash freezes the subject. |
| Beyond the corner | The yard at night: town glow behind a soft treeline, one sodium streetlight, a lit window far off and fireflies. It is also where the type lives. |
| Medium | Colour negative (Kodak Gold-like) printed as a C-type: Hill-curve toe and shoulder per channel with slight crossover, warm halation, and two-scale dye-cloud grain. |
| Tonal range | Print Dmax lands at RGB 19 to 22 and paper white is ≤ 241. Nothing touches 0 or 255. |
| Type | It sits quiet in the lower-left on the dark yard. The band name is in tracked caps in Instrument Sans Medium; the title is in Instrument Serif Italic. Both are knocked out of the process ink to bare board, so they carry the board tooth and the ink's dot gain. |

## Pipeline (`facechords/`)

| Stage | Module | What it does |
|---|---|---|
| 2 | `camera.py`, `layout.py` | Metric pinhole camera (+X right, +Y up, +Z forward). The wall is yawed −14° so the corner recedes. Composition targets in output pixels are solved back into metres. Homographies cover plane mapping and flash shadows. |
| 2 | `wall.py` | Vectorised ray-plane wall in wall-space metres. The clapboard sawtooth uses view parallax, including the visible butt faces above eye level. Edges are box-filtered against the pixel footprint. Paint chips follow the grain and gather at the laps, with silvered cedar under them; there are also hairline cracks, grime, butt joints and nails with rust tears. Point-light shading covers flash and bulb, with analytic lap shadows and the fixture's scallop occluder. The corner board has its return face. |
| 2 | `jeans.py` | Skia paths in the jeans' plane (mm) rasterised at 3 px/mm. A `distance_transform_edt` bevel plus drape folds gives the height field, and the normals come from it. Wear is driven by both hand-placed marks and the relief's convexity. The module also builds dashed topstitching, copper hardware and the wooden clothespins with steel springs. |
| 2 | `fixtures.py` | The clothesline has a three-strand twist and cylinder normals. The porch light has a black cast plate and cap with Phong flash catchlights, a glowing glass jar and wire guard. The night layer holds the sky, treeline, lawn under flash falloff, distant lights and fireflies. |
| 2 | `scene.py` | Ray-casts every layer in row bands at 2× supersampling. It keeps the flash and ambient exposures separate and composites near, mid and far premultiplied. The flash shadow comes from sampling the jeans coverage where each wall point's ray to the flash crosses the line plane. |
| 3 | `optics.py`, `develop.py` | In order: thin-lens circle of confusion per depth layer (circular aperture), hand shake on the ambient layer only, cos^2.5 lens vignette, halation from highlights above 0.85, then the print curve, grain, and a C¹ soft roll into the rails. |
| 4 | `sleeve.py` | HarfBuzz shaping → fontTools → `skia.Path` (shared with `cardiac/typeset.py`). The type is a board knockout with ~0.35 px dot gain. The whole jacket gets one board tooth and is rolled back inside the [18, 242] rails. |
| 5 | `audit.py` | Deterministic gates (below). It also writes the 1:1 crops of the focal waistband, porch light, knee, wall shadow and hem, yard, and type block, plus 300 px and 160 px thumbnails. |

## Gates (`out_album/audit.json`)

| Gate | Threshold | Result |
|---|---|---|
| Reflectance bounds | every channel in [18, 242] | 19 to 241 |
| No clipping | zero pixels at 0 or 255 | 0 / 0 |
| Darkroom Dmax | 0.5th-percentile luminance in [18, 26] | ~20 |
| Highlight ceiling | 99.9th percentile ≤ 242 | pass |
| Surface texture | Laplacian σ ≥ 2 on every non-type review crop | pass |
| Type contrast | worst-case WCAG ≥ 7:1 against a local ring | ~12.6:1 |
| Type margin | ≥ 80 px | 96 px |
| 300 px thumbnail | type still ≥ 3:1 | ~4.5:1 |
| Fonts | bundled, each with its OFL text | pass |

## Review notes (Stage 5)

These are the changes the full-size and 1:1 reviews drove:

* **Shadows:** I thinned and varied the black lines under the laps, and calmed the nails, which read as a grid.
* **Peeling paint:** The first chips read as camouflage blots. They are now sparser, follow the grain, sit on lighter silvered wood, and gather at the laps and the splash zone.
* **Porch light:** It started as a blown-out gray box. It became black cast metal with physically placed flash catchlights. The plate now sits in its own cap's shadow, and the wire guard registers to the glass.
* **Jeans:** The fades are asymmetric now, with the ripped right leg the most worn. The hem is slanted, and the ridges carry more convexity wear. The knee hole shows the pale reverse of the back panel instead of a black slot.
* **Laundry logic:** An early version had one leg cuffed, showing the selvedge. Nobody hangs wet jeans with a cuff rolled, let alone one leg, so both legs now hang with plain hems.
* **Moths:** Moths near the bulb were tried and removed. Against a blown-out wall they vanished, and as warm flutter streaks they read as a glint artifact.
* **Yard:** The night beyond the corner gained a town-glow treeline so it is a place, not a slab, while staying dark enough for the type.

## Fonts

Instrument Sans Medium (a static instance cut from the variable font) and
Instrument Serif Italic are © The Instrument Sans/Serif Project Authors, under the SIL Open
Font License 1.1. The licence texts are in `fonts/`.
