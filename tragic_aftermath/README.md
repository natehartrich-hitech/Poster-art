# TRAGIC AFTERMATH — algorithmic composition in pure Python

This is a 74-second piece, rendered as 48 kHz / 24-bit stereo:
**[`out/tragic_aftermath.wav`](out/tragic_aftermath.wav)**. Two other
encodes of the same master are included:

- [`out/tragic_aftermath.flac`](out/tragic_aftermath.flac): 24-bit lossless,
  10.1 MB, decodes bit-identical to the WAV.
- [`out/tragic_aftermath.mp3`](out/tragic_aftermath.mp3): LAME VBR at its
  highest quality setting, 223 kbps mean, 2.1 MB. Decoded, it measures
  −16.01 LUFS and −1.35 dBTP. A steady world is
broken by one small, unexpected event. Chaos follows, then an aftermath, then a
new equilibrium that is not the old one.

Every sound is computed from arithmetic with numpy and scipy. There are no
samples, sound fonts, MIDI, recordings, downloaded impulse responses or trained
models. Every random generator is seeded, and two renders give bit-identical
files.

```bash
pip install -r requirements.txt
python3 render.py            # render + full audit (incl. 2 determinism re-renders) + plots, ~2.5 min
python3 render.py render     # just the WAV (~15 s)
python3 render.py audit --fast
python3 render.py encode     # FLAC + VBR MP3 from the WAV, each decoded and checked (also part of the default run)
```

`render.py` exits with status 1 if any gate fails.

## The idea, in one paragraph

The score is one elementary cellular automaton, **Rule 193 on a ring of 12
cells**. Each cell is a pitch of a 5-limit just-intonation strip of alternating
pure minor and major thirds, D4 to E7, with A4 = 440 Hz.

1. The ring starts on a 9-generation cycle. One generation is an eighth note of
   0.45 s, so the meter is 9/8.
2. At generation 40 one cell is flipped. That is the only intervention.
3. The ring runs chaotically for 35 generations.
4. It then falls by itself into a *different* 9-cycle.

All three voices are read off the same space-time grid by exact boolean and
transposition operations:

- **Bars** (modal resonators) are the grid itself.
- **Pad** (additive) is the grid ANDed with itself one and two bars earlier, an
  octave down: what has persisted.
- **Bass** (PolyBLEP saw into SVFs) is the lowest live cell on each beat.

Dynamics come from the automaton's novelty: a state not seen in the last 18
generations sets intensity to 1, and intensity then decays by 0.88 per eighth.
The sections are not drawn by hand. They are the event, the lock-in, and the
point where intensity falls below 0.1.

The full lock is in **[DESIGN.md](DESIGN.md)**: tuning table, clock, voices,
room, master, gates, and a log of every change made after the lock and why.

## Pipeline (`ta/`)

| stage | module | what it does |
|---|---|---|
| 1 | `config.py`, `tuning.py` | every constant; the exact `Fraction` tuning table |
| 4 | `ca.py`, `score.py` | the automaton, novelty and intensity, sections; notes by grid operations; fragment rejection |
| 2 | `dsp.py`, `voices.py`, `room.py` | quintic ramps, PolyBLEP, TPT SVF, resonators; the three voices; seeded procedural IR (9 bands, stated RT60) and noise floor |
| 5 | `pipeline.py`, `master.py` | stem gains, pans, fades, FFT convolution, 5 Hz DC HP; own BS.1770; C1 soft limiter; 4× true peak; TPDF dither; int24 |
| 3/6 | `analysis.py`, `gates.py`, `plots.py` | YIN, spectral flux, Bark roughness, harmonic purity, clicks, mono, tail; all gates → `out/report.json`; plots → `out/plots/` |

## Audit (final render, `out/report.json`)

| gate | result | limit |
|---|---|---|
| determinism | 2 separate-process renders (different `PYTHONHASHSEED`) → identical SHA-256 `12b7c5db…` | identical |
| duration | 74.10 s | 60–120 s |
| loudness | −16.01 LUFS | −16 ± 1 |
| true peak | −1.41 dBTP (sample peak −1.41 dBFS; no full-scale code) | ≤ −1.0 dBTP |
| DC | 6.4e-6 | < 1e-4 |
| clicks | worst 4.6× on the master; 0 flags on the master or any stem (bass stem 5.8× at worst) | ≤ 6× outside [−2, +10] ms of onsets |
| alias / inharmonic | ≥ 75.9 dB (bars), 87.3 (pad), 88.7 (bass) | ≥ 50 dB |
| pitch (YIN) | worst 0.15 cents across every pitch of every voice; 0.0002 cents across all 51 bass notes in the stem | ≤ 3 cents |
| onsets | worst 0.99 ms (bars 0.71, pad 0.99, bass 0.58) over all 313 onsets | ≤ 2 ms |
| roughness vs plan | Spearman ρ 0.93 (dry mix), 0.98 (master), 0.95 (score model); S2 > S3 > S4 > S1; steady bars repeat | ρ ≥ 0.75 |
| mono fold-down | −1.26 dB | ≤ 3 dB loss |
| reverb tail | below −60 dBFS from 72.3 s; the last 50 ms peak at −98 dBFS; file ends at 74.1 s | before the end |
| fragments, envelopes, band limits, RT60 | none; 5 ms attacks, quintic C2; bars < 17.9 kHz, pad < 6 kHz; RT60 within 12 % | — |

The soft limiter runs 4× oversampled. It applies at most 4.5 dB of gain
reduction, on 0.04 % of samples. Sections measure S1 −19.7, S2 −12.9, S3 −15.2
and S4 −19.3 LUFS.

![spectrogram](out/plots/spectrogram.png)
![piano roll](out/plots/piano_roll.png)
![loudness](out/plots/loudness.png)
![roughness](out/plots/roughness.png)

## How the measurements work, and their limits

- **Onsets.** Each onset is re-rendered alone. The detector finds the foot of a
  128-point spectral-flux rise. Its own delay is calibrated on a reference
  switched on at a known sample with the same nominal 5 ms quintic attack (for
  the bass, the same unfiltered saw). Against a plain step reference, the
  figures would be 2.6 ms, mostly the slow start of the quintic. The report
  gives both.
  - Blind detection on whole stems finds 98 % of bar onsets and 100 % of bass
    onsets, with precision 1.0.
  - It finds only about 20 % of pad onsets. Pad notes start under the same
    onsets as the bars and swell over 250 ms, so the pad's blind detection is
    informational only.
- **Clicks.** The bass's own saw resets carry pitch-synchronous energy above
  4 kHz, about 13× the local residual RMS. The click scan computes the reset
  instants from the score, excuses ±0.25 ms around each (4.5 % of the bass
  stem's samples), and reports them separately. Everything else in every stem,
  and the whole master, is scanned with no such allowance.
- **Roughness.** The gated measure is Sethares / Plomp–Levelt roughness of the
  dry mix's spectral peaks, per eighth note. It includes amplitude. With every
  frame normalised to unit power, roughness runs *against* the plan (ρ ≈ −0.7):
  the tension is carried by level and brightness (novelty raises both), not by
  rougher intervals. The pad's comma-octave doublings make the equilibria
  slightly rougher per unit of power than the chaos.
- **Bit-identity** holds across processes and hash seeds on one machine. Python
  3.13 / numpy 2.5 / scipy 1.18 / soundfile 0.14 produced the hash above.
  Different FFT or BLAS builds can change the last bit.

## Blind review

The plots and the report (with the file name stripped) were given to a
reviewer that had not seen the code or the idea. This happened twice, each time
with a fresh reviewer.

- **Round 1.** The reviewer named the process exactly. It decoded the piano
  roll into a grid and found Rule 193 on a 12-cell ring, with 2 147 of 2 148
  cell updates fitting. The single exception was the one-cell flip. It also
  found the 35-generation transient, the second period-9 cycle, the pad as
  G ∧ G₋₉ ∧ G₋₁₈, the bass as the lowest live cell per beat, and velocity
  following novelty.
  - Its main defects: monotony; an ending that faded to nothing followed by
    7 s of dead air; low-end smear; a skipped determinism check counted as a
    pass.
  - Fixes: the event moved to the same cycle phase two bars earlier, giving an
    identical trajectory and 17 bars instead of 20. A ring-out ending replaced
    the fade to nothing, the low-band RT60 was shortened, the pad partials were
    tapered, and the audit was made stricter.
- **Round 2.** The reviewer again named the process exactly ("rule 193 … no
  conflicts"), including the flip at generation 40 and the ×0.88 decay.
  - Its main defects: the roughness gate passing on level rather than harmony;
    the loops; the comma clashes; an ending on the weakest eighth; broadband
    streaks at the loudest moments.
  - Fixes: the piece now ends on a downbeat with the bass rule re-applied, and
    the low-band RT60 is shorter.
  - The streaks were measured and are the bars' high modes, not limiting. The
    limiter was oversampled anyway.

[DESIGN.md](DESIGN.md#changes-made-after-the-lock-and-why) lists every finding
and either the change made or why it stands. The findings that stand are
musical choices, not gate failures:

- **Repetition.** The two equilibria are literal 9-generation loops, about 75 %
  of the score.
- **Roughness.** The tension curve is carried by level and brightness, not by
  interval roughness.
- **Tuning.** The comma-shifted octaves and the F/F♯ and C/C♯ cross-relations
  come from the lattice.
