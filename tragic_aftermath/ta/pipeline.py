"""Score -> stems -> mix -> room -> master. Deterministic end to end."""
from __future__ import annotations

import hashlib

import numpy as np

from . import config as C
from . import ca, dsp, master, room, score, voices

VOICES = ("bars", "pad", "bass")


def compose() -> tuple[dict, list]:
    auto = ca.automaton()
    notes = score.build(auto)
    frag = score.fragment_report(notes)
    if not frag["pass"]:
        raise RuntimeError("score rejected (fragments): " + "; ".join(frag["problems"]))
    return auto, notes


def render(path: str | None = None) -> dict:
    auto, notes = compose()
    stems = {v: voices.render_stem(v, notes) for v in VOICES}

    # explicit per-voice gains: each dry stem is set to its loudness target relative to the bars
    stem_lufs = {v: master.integrated_loudness(stems[v]) for v in VOICES}
    gains = {v: 10 ** ((C.STEM_TARGET_LU[v] - (stem_lufs[v] - stem_lufs["bars"])) / 20.0)
             for v in VOICES}
    dry = sum(gains[v] * stems[v] for v in VOICES)

    fade = (dsp.gen_ramp(C.N_SAMPLES, *C.FADE_IN_GENS, up=True)
            * (C.FADE_OUT_FLOOR + (1.0 - C.FADE_OUT_FLOOR)
               * dsp.gen_ramp(C.N_SAMPLES, *C.FADE_OUT_GENS, up=False)))
    dry = dry * fade

    wet = room.reverb(dry)
    mix = dsp.highpass_dc(dry + wet)
    floor = room.noise_floor()
    y, minfo = master.master(mix, floor)
    q = master.dither_quantise(y)
    if path:
        master.write_wav(path, q)
    return {
        "auto": auto, "notes": notes, "stems": stems, "stem_lufs": stem_lufs, "gains": gains,
        "fade": fade, "dry": dry, "wet": wet, "mix": mix, "floor": floor,
        "master_float": y, "master_q": q, "master_info": minfo,
        "pcm_sha256": hashlib.sha256(np.ascontiguousarray(q).tobytes()).hexdigest(),
    }
