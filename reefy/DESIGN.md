# REEFY — *Semi-Conscious* · Stage 1 art-direction lock

Fictional 1970s roots-reggae LP. Square `2048 x 2048` front sleeve, pure
Python, no image models, no photos, no raster templates. Every random
generator is seeded.

## 1. Production pipeline being emulated

**A 35 mm colour negative, shot into the sun at golden hour, printed as a
C-type darkroom print, then reproduced full-bleed on a laminated
board sleeve.** The sleeve is the kind a small Kingston or London label would
have made around 1976: one strong photograph, a soft fat serif, no
graphic design beyond that.

* Camera: 35 mm SLR, ~41° vertical field, sitting low on the sand (eye
  height 0.95 m), tilted up 3°. Focus at the hammock (≈ 9.7 m), around f/4,
  so the near sand and the sky go slightly soft and the sun's disc becomes a
  round aperture blob.
* Film: daylight colour negative, slightly overexposed into the sun. Warm
  red-orange halation around everything over 0.85, plus two-scale clumped
  grain, strongest in the mid-shadows.
* Print: warm, slightly magenta C-type paper. Shadows bottom out on a
  violet-black Dmax around RGB 20, and paper white stops at RGB 242.
* Sleeve: printed card with a faint board tooth. The type is **reversed out
  of the photograph to a cream tint**, the way a period printer would do
  it, so dark ink spreads a fraction of a pixel into the letter edges.

## 2. The picture: "the sun lies down too"

A woven cotton hammock with a macramé fringe hangs between a leaning palm (in
frame, right) and a second palm off frame left, 9–10 m from the camera. Someone
lies in it with a straw hat over their face and one knee up. One arm hangs
over the side, and the fingertips nearly touch the sand.

* The sun sits low (9°) in the open sky just above the sleeper. Everything
  in the hammock is a backlit silhouette with a hot Fresnel rim on the
  sun-facing edges and warm translucency in the straw brim, fringe and
  palm leaflets.
* The low sun throws the hammock's shadow 5–7 m toward the camera. The
  stretched sleeper, the trailing hand and the rope lines fill the
  foreground sand. That shadow is the second subject: the body awake on the
  sand while the person sleeps.
* A line of seaweed wrack, a trail of footprints walking to the hammock, a
  lapping shoreline, a glitter path, long sunset stratus, and a hazy reef
  islet on the far left horizon.

## 3. Palette and tonal range

| Zone | Target (sRGB, after print curve) |
|---|---|
| Silhouette Dmax | ~ (20, 18, 24): violet-black, never below 18 |
| Upper sky | dusty violet-indigo ~ (70–100, 55–75, 95–115) |
| Mid sky | rose to apricot |
| Horizon and sun glow | peach-gold, with the sun disc rolling into the shoulder at ≤ 242 |
| Sunlit sand | warm ochre-rose |
| Sand in the hammock's shadow | cool mauve |
| Cream type | ~ (236, 220, 184), reversed out |

All channels are rolled into `[18, 242]` by a smooth curve. Nothing clips.

## 4. Typography (restrained, period)

* **REEFY**: Fraunces, static instance cut at SOFT 100 / WONK 1 / opsz 144 /
  wght 900. It is the open-licence answer to the soft, fat 70s display
  serifs (the Cooper/Windsor family of looks). Upper left, in the dark
  violet sky, cream, modest size.
* *Semi-Conscious*: Fraunces Italic, SOFT 100 / wght 420, under the name.
* Catalogue number `TWL 7704` · `STEREO` (fictional label, Tidewater),
  small Fraunces text cut, lower right.

All fonts live in `reefy/fonts/` with the OFL text. Nothing is read from the
system font directories.
