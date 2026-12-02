# TRAGIC AFTERMATH — composition lock (Stage 1)

A deterministic 48 kHz / 24-bit stereo WAV of about 88 s. Every sound is computed
from arithmetic: no samples, sound fonts, MIDI, recordings, downloaded impulse
responses or trained models. Every random generator is seeded from `SEED`.
These three decisions were fixed before any synthesis code was written.

## 1. Tuning and time

### Tuning: a 5-limit just-intonation lattice (a "Tonnetz strip")

Twelve pitches are linked by alternating pure minor thirds (6/5) and pure major
thirds (5/4). Any two steps make a pure fifth (3/2). The strip is anchored so
that A4 is exactly 440 Hz, which puts the first pitch at D4 = 880/3 Hz.

| cell | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| name | D4 | F4 | A4 | C5 | E5 | G5 | B5 | D6⁺ | F♯6 | A6⁺ | C♯7 | E7⁺ |
| ratio to D4 | 1 | 6/5 | 3/2 | 9/5 | 9/4 | 27/10 | 27/8 | 81/20 | 81/16 | 243/40 | 243/32 | 729/80 |
| Hz | 293.333 | 352 | 440 | 528 | 660 | 792 | 990 | 1188 | 1485 | 1782 | 2227.5 | 2673 |

Every three neighbouring cells form a pure triad. The triads alternate minor
and major: Dm, F, Am, C, Em, G, Bm, D, F♯m, A. The low end of the strip sits on
the flat side (D minor), and the high end sits on the sharp side (D/A major).
Because the strip moves upward by fifths, the second D, A and E (marked ⁺) are a
syntonic comma (81/80, 21.5 cents) above the octave of the first ones. That is
intended: the lattice never quite returns home.

The other voices derive their pitches from the same table by **octave
transposition only** (exact powers of two). The pad sounds cell *c* at f_c/2,
which spans D3 to E6. The bass sounds the cell's pitch moved into
[73.333, 146.667) Hz, the D2 octave.

### Time: one clock, integer samples

* Sample rate 48 000 Hz.
* **One CA generation = one eighth note = 21 600 samples (0.45 s).**
* The structural process below has period 9 in both of its stable states, so the
  meter is **9/8** (3 + 3 + 3). One bar is 9 generations, 194 400 samples, or
  4.05 s. The dotted quarter is 44.44 BPM.
* Generation *t* starts at sample `14 400 + 21 600·t`. Every onset and note end
  is an integer computed from this formula. No time is accumulated in floating
  point.
* The piece has 180 generations (20 bars), then a 7.0 s tail. The file is
  4 238 400 samples, 88.3 s.

## 2. Voice budget: three voices, one synthesis method each

| voice | method | register (fundamentals) | role |
|---|---|---|---|
| **Bars** | modal resonators struck by shaped noise. Three two-pole resonators per note at 1, 4 and 10 × f (the tuned-bar ratios). A mode is used only if it lies below 18 kHz | D4 293.3 Hz – E7 2673 Hz | the automaton itself: one bar per cell |
| **Pad** | additive: integer harmonics only, stopping below 6 kHz | D3 146.7 Hz – E6 1336.5 Hz | what has held steady for two bars |
| **Bass** | band-limited subtractive: a PolyBLEP sawtooth into two cascaded TPT state-variable low-passes (24 dB/oct) | D2 73.3 Hz – C♯3 139.2 Hz | the lowest sounding bar at each beat |

Every envelope, gain change and fade uses the C2 quintic
`q(t) = t³(t(6t − 15) + 10)`. Bars use a 5 ms attack and a 90 ms damper
release. The pad uses a 5 ms "chiff" to 35 % plus a 250 ms swell, with a
200 ms release. The bass uses a 5 ms attack and a 60 ms release.

Voice details (all values in `ta/config.py`):

* **Bars**: the fundamental mode has T60 = 3.6 s at D4, scaled by (f/D4)^−0.35.
  Modes 4 and 10 decay at 0.32× and 0.11× that. Mode amplitudes are 1,
  0.28·(0.45 + 0.55v) and 0.10·v, so harder strokes are brighter. The excitation
  is a 4 ms seeded noise burst under a quintic rise and fall.
* **Pad**: partial k has amplitude k^−1.3, even partials ×0.6, tilted by
  exp(−0.06(k − 1)(1 + I)). Phases are seeded.
* **Bass**: every saw starts at phase 0.5, its zero crossing. The cutoff opens
  at note-on to 900·2^(1.2 I) Hz and falls over 200 ms (quintic) to the
  sustain value 150·2^(2.3 I) Hz. Level is 0.55 + 0.45·I.

## 3. The one structural idea: one perturbed cellular automaton

The whole score is **a single elementary cellular automaton, Wolfram Rule 193,
on a ring of 12 cells.** Rule 193 is Rule 110 mirrored left-to-right, with live
and dead cells swapped. It is the same "edge of chaos" class-4 automaton. Cell
*c* is the pitch in cell *c* of the tuning table, and generation *t* is the
*t*-th eighth note.

1. **Equilibrium A (generations 0–57).** The ring starts on a 9-generation
   cycle. At generation 0 it holds state 3640: cells 3–5 and 9–11, a C-major
   triad and an A-major triad. It is *spatially* periodic with period 6, so the
   low half of the strip (D minor side) and the high half (sharp side) play the
   same shapes in lock-step. The bar is a repeating 9/8 figure.
2. **The event (generation 58, the 5th eighth of bar 7).** One cell is flipped:
   cell 0, the lowest D, is born where it should not be. This is a boolean XOR
   of a one-cell mask into the grid. Nothing else is touched.
3. **Chaos (generations 58–92).** The broken symmetry spreads at up to one cell
   per generation and the ring becomes aperiodic for 35 generations. Rule 110's
   big triangles show up as filled triangles of sustained notes.
4. **New equilibrium B (generation 93 onward).** The ring falls by itself into
   a *different* 9-generation cycle. It is asymmetric and denser, and it is
   anchored by the low D-minor triad (cells 0–2) sounding together every bar.
   No rule, parameter or note is changed to make this happen.

All three voices are read off the same space-time grid G[t, c]. They use only
the exact operations allowed in Stage 4:

* **Bars** = G. A birth (0 → 1) strikes the bar. A run of live generations
  sustains it, and death damps it.
* **Pad** = G ∧ shift(G, 9) ∧ shift(G, 18), transposed down an octave. It holds
  only the notes that were also alive one bar and two bars earlier. It doubles
  the bars in a stable cycle, falls apart in the chaos, and comes back two bars
  after the new cycle locks in.
* **Bass** = on each beat downbeat (boolean mask t ≡ 0 mod 3), the lowest live
  cell (set difference L \ U(L), where U(L) is every cell above some live
  cell), transposed by octaves. In A this gives the repeating line C–F–D
  (F-major colour). In B it gives A–D–F (D minor). Repeated pitches are tied.

### Dynamics come from the same automaton

**Novelty** n(t) = 1 if the ring's state at t did not occur in the previous 18
generations, else 0. The history before t = 0 is primed with cycle A, which has
been running "forever". **Intensity** I(t) = max(n(t), 0.88 · I(t − 1)).
Bar velocity is 0.36 + 0.64·I. The bass's cutoff and level rise with I, and the
pad gets softer as I rises. Intensity therefore jumps to 1 on the flipped
generation (the shock). It stays at 1 through the chaos and for the first,
still unfamiliar, cycle of B. It then decays over about three bars (the
aftermath) once the world starts repeating itself again.

### Sections (derived from the automaton, not drawn by hand)

| section | generations | bars |
|---|---|---|
| S1 equilibrium A | 0–57 | 1 – 7.4 |
| S2 chaos | 58–92 | 7.4 – 11.3 |
| S3 aftermath | 93–119 (until I < 0.1) | 11.3 – 14.3 |
| S4 new equilibrium B | 120–179 + tail | 14.3 – 20 |

The dry mix fades in over bar 1 (joining a world already in motion) and fades
out over bars 19–20. Both fades are quintic. The new equilibrium continues past
what we hear, and the hall rings on.

### Planned tension curve (checked against measured roughness)

Planned per-bar tension, on a 0–1 scale:

| bars | 1 | 2–6 | 7 | 8–10 | 11 | 12 | 13 | 14 | 15–18 | 19 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tension | 0.05 | 0.15 | 0.55 | 1.0 | 0.85 | 0.55 | 0.35 | 0.28 | 0.25 | 0.15 | 0.05 |

Bar 1 and bars 19–20 are under the fades. B is planned slightly *above* A,
because the new equilibrium is denser and lower: it carries more weight than
the old one. The gate requires per-bar sensory roughness to rank-correlate
with this plan (Spearman ρ ≥ 0.75). In A and in settled B, beat roughness must
repeat bar to bar, so it cannot spike at random.

## Room (Stage 2)

* **Impulse response**: seeded Gaussian noise, split into 9 octave bands by
  complementary raised-cosine masks in the FFT domain. Each band has its own
  exponential decay. The left and right channels use independent seeds. There
  is a 22 ms pre-delay, a 30 ms quintic build-up, and a 0.5 s quintic fade at
  the 4.5 s truncation.

  | band (Hz) | 63 | 125 | 250 | 500 | 1k | 2k | 4k | 8k | 16k |
  |---|---|---|---|---|---|---|---|---|---|
  | RT60 (s) | 3.2 | 3.0 | 2.8 | 2.6 | 2.4 | 2.0 | 1.5 | 1.0 | 0.6 |

  Mid-band RT60 (500 Hz–1 kHz) is 2.5 s. The IR is applied by FFT convolution.
* **Noise floor**: three seeded noise bands (30–150 Hz rumble, 150 Hz–3 kHz air,
  3–12 kHz hiss), mixed to about −80 dBFS RMS in the master. It fades in and out
  with the quintic.

## Mix and master (Stage 5)

* **Per-voice gains** are explicit. Each dry stem's BS.1770 loudness is set
  relative to the bars: pad −6 LU, bass −4.5 LU. Pans are constant power. Bars
  run from −0.55 (cell 0) to +0.55 (cell 11). The pad mirrors them, from +0.45
  to −0.45, so the two voices on one pitch class sit apart. The bass is centred.
* Fades are applied, then the room. The wet signal is scaled to 0.75× the dry
  RMS, summed, and given a 5 Hz 2nd-order Butterworth DC high-pass. The noise
  floor is then added.
* **Loudness** uses its own BS.1770-4 implementation: K-weighting at 48 kHz,
  400 ms blocks with 75 % overlap, a −70 LUFS absolute gate and a −10 LU
  relative gate. The pre-gain is iterated until the *limited* master reads
  −16.00 LUFS.
* **Limiter**: a C1 soft clipper. It is linear up to 0.70. Above that,
  y = 0.70 + 0.15·tanh((|x| − 0.70)/0.15), which never reaches 0.85
  (−1.41 dBFS). If the 4× true peak exceeds −1.05 dBTP, the ceiling is lowered
  and the loop repeats.
* **True peak**: 4× oversampling by polyphase resampling with a 385-tap
  Kaiser(β = 12) windowed sinc.
* **Dither**: seeded TPDF (±1 LSB), rounded to signed 24-bit integers, written
  as PCM_24.

## Gates (Stage 6)

`python render.py` renders, audits and plots. The audit writes
`out/report.json`. Each gate is measured on the written file or, where it
concerns one voice, on that voice rendered alone.

| gate | how it is measured | limit |
|---|---|---|
| determinism | two extra renders, each in a fresh interpreter with a different `PYTHONHASHSEED`; file SHA-256 | identical |
| finite / duration / DC | float stages; file length; per-channel mean of the file | no NaN/Inf; 60–120 s; < 1e-4 |
| loudness / true peak / full scale | BS.1770 above; 4× true peak; int24 codes | −16 ± 1 LUFS; ≤ −1 dBTP; no ±full-scale code |
| clicks | 4 kHz 4th-order HP (zero phase), 20 ms local RMS floored at 1 LSB; the onset windows [−2, +40] ms are excluded. Run on the master and on each stem alone. In the bass stem, the saw's own resets (±0.25 ms, computed from the score) are reported separately | ≤ 6× |
| alias | probe of every pitch of every voice; Blackman-Harris spectrum; energy at k·f0 vs everything else | ≥ 50 dB |
| pitch | YIN on probes of every pitch of every voice, and on every bass note inside the bass stem | ≤ 3 cents |
| onsets | each onset re-rendered alone; foot (10 %) of the cumulative 128-point spectral flux. The detector delay is calibrated on a reference switched on at a known sample with the same nominal attack: a sinusoid, or for the bass the same unfiltered saw | ≤ 2 ms |
| roughness | spectral peaks of the dry mix per eighth note; Bark-domain Plomp–Levelt sum over peak pairs; averaged per beat and per bar | ρ ≥ 0.75; S2 > S3 > S4 > S1; no beat > 1.5× its bar-position median in bars 2–6 and 15–18 |
| mono / tail / fragments | loudness of (M, M) vs stereo; 50 ms RMS; score checks | ≤ 3 dB loss; < −60 dBFS before the end; none |
| envelopes / band limits / room | constants and the quintic's end derivatives; highest component; T30 per octave band of the IR | ≥ 5 ms / ≥ 10 ms; < 20 kHz; RT60 within 15 % |

## Changes made after the lock, and why

The tuning, clock, voice budget and structural process are unchanged.

1. **Attacks shortened to 5 ms** (pad chiff from 10 ms, bass from 8 ms). The
   onset gate measures the foot of the attack. Longer quintic attacks put the
   measured foot later than ±2 ms. 5 ms is still the required minimum.
2. **Bar T60 raised from 2.2 s to 3.6 s; velocity floor raised from 0.30 to
   0.36; wet gain raised from 0.55 to 0.75; pad −6 LU and bass −4.5 LU.** With
   the first settings, the bars' transients forced up to 7 dB of limiting to
   reach −16 LUFS. With these, the maximum is 4.2 dB, on 0.05 % of samples.
3. **Bass filter peak raised to 900·2^(1.2 I) Hz.** A darker note-on hid the
   onset under the filter's group delay.
4. **Bass saw start phase fixed at 0.5** (it was random). With a random phase,
   where the first reset fell moved the measured onset by up to about 2 ms. Now
   every note starts at the zero crossing.
