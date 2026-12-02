"""Every constant the piece depends on. Nothing else in the package hard-codes a number
that affects the audio, so DESIGN.md can be checked against this one file."""
from __future__ import annotations

from fractions import Fraction

SEED = 1_947_022          # root of every random generator (np.random.default_rng([SEED, ...]))

# ---------------------------------------------------------------- clock
FS = 48_000
GEN = 21_600              # samples per CA generation = one eighth note (0.45 s)
BEAT_GENS = 3             # 9/8 = 3 + 3 + 3
BAR_GENS = 9
LEAD_IN = 14_400          # samples before generation 0 (0.30 s)
N_GENS = 154              # 17 bars and the downbeat of the 18th, which rings
TAIL = 216_000            # 4.5 s after the last generation (final ring 3 s + 1.5 s)
N_SAMPLES = LEAD_IN + N_GENS * GEN + TAIL


def gen_sample(t: int) -> int:
    """Integer sample index where generation t starts. The only time formula in the piece."""
    return LEAD_IN + GEN * int(t)


# ---------------------------------------------------------------- tuning (5-limit Tonnetz strip)
N_CELLS = 12
ROOT = Fraction(880, 3)                     # D4, so that cell 2 (A4) is exactly 440 Hz
STEP_RATIOS = (Fraction(6, 5), Fraction(5, 4))   # alternating m3, M3
CELL_NAMES = ("D4", "F4", "A4", "C5", "E5", "G5", "B5", "D6+", "F#6", "A6+", "C#7", "E7+")
BASS_LO = Fraction(220, 3)                  # D2 = 73.333 Hz; bass range is [BASS_LO, 2*BASS_LO)

# ---------------------------------------------------------------- the automaton
RULE = 193                # Wolfram numbering; = Rule 110 mirrored with live/dead exchanged
INIT_STATE = 3640         # bit c = cell c; cells 3,4,5,9,10,11 -- a state on the 9-cycle "A"
EVENT_GEN = 40            # 5th eighth of bar 5 (same phase of cycle A as 58: identical trajectory)
EVENT_MASK = 1 << 0       # XOR: cell 0 (D4) is born where it should not be
NOVELTY_WINDOW = 18       # a state is "new" if it was not seen in the previous 18 generations
INTENSITY_DECAY = 0.88    # I(t) = max(n(t), 0.88 * I(t-1))
PAD_MEMORY = (9, 18)      # pad = G & shift(G, 9) & shift(G, 18)

# ---------------------------------------------------------------- voices
BAR_MODES = (1, 4, 10)            # tuned-bar mode ratios (harmonic)
BAR_MODE_MAX_HZ = 18_000.0
BAR_T60_D4 = 3.6                  # s, fundamental mode at D4; scales as (f/D4)^-0.35
BAR_MODE_T60_SCALE = (1.0, 0.32, 0.11)
BAR_ATTACK = 240                  # 5 ms
BAR_RELEASE = 4_320               # 90 ms damper
BAR_BURST = 192                   # 4 ms noise excitation
VEL_FLOOR = 0.36                  # velocity = VEL_FLOOR + (1-VEL_FLOOR) * I

PAD_MAX_HZ = 6_000.0
PAD_TAPER_HZ = 4_000.0            # partials fade out (quintic) from here to PAD_MAX_HZ
PAD_CHIFF = 240                   # 5 ms to 35 %
PAD_CHIFF_LEVEL = 0.35
PAD_SWELL = 12_000                # 250 ms to 100 %
PAD_RELEASE = 9_600               # 200 ms

BASS_ATTACK = 240                 # 5 ms
BASS_RELEASE = 2_880              # 60 ms
BASS_FILTER_SWEEP = 9_600         # 200 ms quintic cutoff fall from peak to sustain
BASS_PHASE0 = 0.5                 # every bass saw starts at its zero crossing (value 0, first reset half a period in)

# relative stem loudness targets (LU, BS.1770 on the dry stems) -> explicit per-voice gains
STEM_TARGET_LU = {"bars": 0.0, "pad": -6.0, "bass": -4.5}

# constant-power pan positions in [-1, 1]
def bar_pan(c: int) -> float:
    return -0.55 + 1.10 * c / (N_CELLS - 1)


def pad_pan(c: int) -> float:
    return 0.45 - 0.90 * c / (N_CELLS - 1)


BASS_PAN = 0.0

# planned tension per bar (0..1), checked against measured roughness (DESIGN.md, Stage 3)
TENSION_PLAN = (0.05, 0.15, 0.15, 0.15, 0.55, 1.0, 1.0, 1.0, 0.85,
                0.55, 0.35, 0.28, 0.25, 0.25, 0.25, 0.15, 0.05)

# ---------------------------------------------------------------- room
RT60_BANDS_HZ = (63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)
RT60_S = (1.6, 1.9, 2.2, 2.4, 2.4, 2.0, 1.5, 1.0, 0.6)
IR_PREDELAY = 1_056               # 22 ms
IR_BUILD = 1_440                  # 30 ms quintic build-up
IR_LEN = 216_000                  # 4.5 s
IR_FADE = 24_000                  # 0.5 s quintic fade at truncation
WET_GAIN = 0.75                   # wet RMS relative to dry RMS, before summing
NOISE_FLOOR_DBFS = -80.0
NOISE_FADE = 24_000               # fade-in
NOISE_FADE_OUT = 96_000           # 2 s fade-out at the end of the file

FADE_IN_GENS = (0, 9)             # quintic 0 -> 1 across bar 1
FADE_OUT_GENS = (135, 153)        # quintic 1 -> FADE_OUT_FLOOR across bars 16-17
FADE_OUT_FLOOR = 0.25             # -12 dB: the last bar stays audible
FINAL_RING = 144_000              # 3 s: notes still sounding at the last generation ring out

# ---------------------------------------------------------------- master
TARGET_LUFS = -16.0
LIMIT_KNEE = 0.70                 # linear below this (|x|), tanh shoulder above
LIMIT_CEIL = 0.85                 # asymptote of the shoulder (-1.41 dBFS)
TP_MAX_DBTP = -1.0
DC_HPF_HZ = 5.0
