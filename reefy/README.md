# REEFY — *Semi-Conscious* (1970s reggae LP sleeve, pure Python)

A `2048 x 2048` front sleeve for a fictional, very chilled-out 1976 roots
reggae album. It is built from geometry, procedural texture and font outlines
only: no image models, no photographs, no raster templates. Every random
generator is seeded, so the render is deterministic.

![sleeve](../out/reefy/thumb_512.png)

```bash
pip install -r requirements.txt     # numpy scipy skia-python uharfbuzz fonttools Pillow
python3 -m reefy.render             # ~2.5 min: render, audit, write out/reefy/
python3 -m reefy.render --size 1024 --ss 1   # quick preview, same pipeline
```

## The picture

Someone dozes in a woven cotton hammock on a beach at golden hour, with a
straw hat over their face and one knee up. One arm trails over the side, and
the fingertips nearly touch the sand. The sun hangs 9° above the sea just
over the sleeper, so everything is backlit. The low sun stretches the
hammock's shadow 5–7 m toward the lens, and the raised knee and the trailing
hand come back as long shapes across the foreground. That is the
"semi-conscious" double: the body on the sand is more awake than the person.
The DESIGN.md lock covers the stock, palette and type decisions.

## Pipeline

| Stage | Module | What it does |
|---|---|---|
| 1 | `DESIGN.md` | Era lock: 35 mm colour negative into the sun → warm C-type print → board sleeve, palette, type restraint |
| 2 | `geom.py`, `ground.py`, `sky.py`, `noise.py` | Metric camera (+X right, +Y up, +Z forward, 0.95 m lens height, 3° up-tilt). Each pixel's ray hits the sky or the plane Y = 0. The sea's normals come from 26 wave trains plus fBm chop. Each component fades out before its wavelength reaches twice the pixel footprint, measured along its own direction (anisotropic at grazing angles), and the lost slope variance widens the Beckmann sun lobe and the glossy reflection spread. The near sea therefore glints and the far sea becomes a smooth glitter column with vertically streaked reflections. The sand carries filtered dunes, warped wind ripples, grain, weathered footprints, shell chips, a seaweed wrack line, wet sand, a swash sheet and lace foam. The sky has a Mie aureole, a horizon haze band and stratus on a 1.9 km deck that is Nyquist-filtered toward the horizon. A reef islet is sampled by the same sky function, so it appears in the sea reflection |
| 2 | `figures.py` | The hammock, sleeper, ropes, macramé fringe, palm trunk and fronds are skia paths on vertical **planar cut-outs**. One 3×3 homography projects a cut-out onto the screen. One affine map projects the same path along the sun's rays into a top-down shadow map. So the hard cast shadow (with a 3 cm penumbra) is exactly the silhouette as the sun sees it |
| 2 | `shade.py` | Silhouettes are rasterised at 2x. The inside distance transform gives a round bevel height field, and its gradient gives normals. Shading is linear float32 HDR: wrap-diffuse fill from the east sky and the sunlit sand, a tight Fresnel rim on sun-facing edges, and transmission in thin parts (leaflets, straw brim, fringe). Overlapping parts share the normals of their union, so only true outer edges catch the rim. The cotton bed glows with faint woven bands and gathered creases, and the sleeper shows through it as a shadow |
| 3 | `film.py` | In optical order: circular-aperture depth of field (a blur stack keyed on camera depth, focused at 9.7 m), vignette and faint aperture ghosts, 4-scale red-orange halation from everything over 0.85, then two-scale clumped dye-cloud grain added in log exposure, weighted toward the mid-shadows and held back in clean highlights. A warm C-type logistic print curve rolls everything into `[18, 242]`, and a ±1 % board tooth finishes the print |
| 4 | `typeset.py`, `render.py` | HarfBuzz shaping → fontTools outlines → `skia.Path`. Fraunces (OFL) static instances are cut from the variable font: SOFT 100 / WONK 1 / wght 900 for **REEFY**, the soft italic for *Semi-Conscious*, and a text cut for `STEREO · TWL 7704`. The type is **reversed out** of the photograph to a cream tint on the same board tooth, with ink mottle and ~0.4 px of dark-ink spread into the knockout |
| 5 | `audit.py` | Gates below, 1:1 crops of the focal subject, sand, trunk, shore and type, plus 160 px and 512 px thumbnails |

## Gates (`out/reefy/audit.json`)

| Gate | Threshold |
|---|---|
| Reflectance bounds | every channel in `[18, 242]` |
| No clipping | zero pixels at 0 or 255 |
| Darkroom Dmax | 0.1th-percentile luma in `[18, 30]` |
| Highlight reach | 99.9th-percentile luma in `[225, 242]` (no muddy ceiling) |
| Silhouettes keep shadow detail | median silhouette luma in `(20, 60)` |
| Real surface texture | Laplacian std ≥ 2 in the focal, sand, trunk and shore crops |
| Type contrast (WCAG) | ≥ 4.5:1 against the local median background, ≥ 3:1 against its 90th percentile |
| Type clearance | every text item ≥ 24 px from any silhouette |
| Thumbnail | title ≥ 3:1 at 160 px |
| Bundled fonts only | every font loaded from `reefy/fonts/`, OFL text present |

## Review notes (what full-zoom review changed)

* The hat floated above the head. It now rests over the face.
* The torso was drawn in front of the hammock's near wall, which made hard
  slab edges and a striped "boat". Draw order now follows depth (body, then
  fabric, then the trailing arm), and parts in one silhouette share union
  normals, so there are no internal rim seams.
* Spiky tassels read as a comb. They are now a diamond-net macramé band with
  thread tassels.
* The far-islet palms read as wind turbines. The islet is now a bushy tree
  line with a few drooping palms.
* Paired heel and forefoot ellipses read as coffee beans at this grazing
  angle. The footprints are now soft, weathered hollows.
* Sand inside the shadow went flat. Directional skylight from the bright sun
  side now keeps the ripples readable in the shade.
* The trunk base ended in a slanted pencil point on a dark disc. It is now
  cut level with the sand, with root humps, and sinks into its mound.
* Frond midribs showed pinholes between leaflet bases. Leaflets now tuck
  under a wider rachis, and a few are torn out.
* The first print was pale and the type failed contrast. The upper sky was
  deepened, the aureole tightened, and exposure and saturation set for a
  1970s C-type.

## Fonts and naming

Fraunces is © The Fraunces Project Authors, SIL Open Font License; the
licence is in `reefy/fonts/OFL-fraunces.txt`. Reefy, *Semi-Conscious* and
the Tidewater label (`TWL 7704`) are fictional. No real label marks are
reproduced.
