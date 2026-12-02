"""Stage 6: every gate, measured on the written file (or, where a gate is about one voice, on
that voice rendered alone). Returns a JSON-serialisable report and the arrays the plots need."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys

import numpy as np
from scipy import stats

from . import analysis as A
from . import config as C
from . import dsp
from . import master as M
from . import pipeline
from . import room
from . import score
from . import voices as V

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOICES = pipeline.VOICES


def _gate(value, limit: str, ok: bool, **extra) -> dict:
    d = {"value": value, "limit": limit, "pass": bool(ok)}
    d.update(extra)
    return d


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ determinism
def determinism(main_path: str, n: int = 2) -> dict:
    """Render n more times, each in a fresh interpreter with a different PYTHONHASHSEED, and
    compare file hashes with the main render."""
    code = "import sys; from ta import pipeline; pipeline.render(sys.argv[1])"
    hashes = []
    for i in range(n):
        p = os.path.join(ROOT, "out", f"_determinism_{i}.wav")
        env = dict(os.environ, PYTHONHASHSEED=str(i + 1), PYTHONPATH=ROOT)
        subprocess.run([sys.executable, "-c", code, p], cwd=ROOT, env=env, check=True)
        hashes.append(file_sha256(p))
        os.remove(p)
    main = file_sha256(main_path)
    ok = all(h == main for h in hashes)
    return _gate(main, "SHA-256 identical across renders", ok, separate_process_renders=hashes)


# ------------------------------------------------------------------ pitch and alias
def _distinct_pitches(notes, voice):
    return sorted({float(n.freq) for n in notes if n.voice == voice})


def yin_cents(x: np.ndarray, f: float, start: int) -> float:
    fmin, fmax = f / 1.5, f * 1.5
    L = 6 * int(C.FS / fmin) + 4 * int(C.FS / fmin)
    return float(A.cents(A.yin(x[start:start + L], fmin, fmax), f))


def pitch_and_alias(notes, stems) -> tuple[dict, dict]:
    probes, purity = {}, {}
    for v in VOICES:
        rows, prow = [], []
        for f in _distinct_pitches(notes, v):
            x = V.probe(v, f, seconds=2.0, level=0.6)
            rows.append({"hz": round(f, 4), "cents": round(yin_cents(x, f, int(0.25 * C.FS)), 4)})
            prow.append({"hz": round(f, 4), "db": round(A.harmonic_purity_db(x, f, 0.25, 1.0), 2)})
        probes[v] = rows
        purity[v] = prow
    # in context: every bass note, measured in the bass stem rendered alone
    bass_stem = stems["bass"].sum(axis=0)
    ctx = [abs(yin_cents(bass_stem, n.hz, n.on + int(0.3 * C.FS)))
           for n in notes if n.voice == "bass"]
    worst_probe = max(abs(r["cents"]) for v in VOICES for r in probes[v])
    pitch = _gate(round(max(worst_probe, max(ctx)), 4), "|error| <= 3 cents",
                  max(worst_probe, max(ctx)) <= 3.0,
                  probe_worst_cents=round(worst_probe, 4),
                  bass_in_context_worst_cents=round(max(ctx), 4),
                  bass_in_context_notes=len(ctx), probes=probes)
    worst = min(r["db"] for v in VOICES for r in purity[v])
    alias = _gate(worst, ">= 50 dB harmonic over alias/inharmonic energy", worst >= 50.0,
                  per_voice_min_db={v: min(r["db"] for r in purity[v]) for v in VOICES},
                  probes=purity)
    return pitch, alias


# ------------------------------------------------------------------ onsets
def onsets(notes, stems) -> dict:
    out, ok = {}, True
    for v in VOICES:
        t = A.onset_timing(notes, v)
        sched = np.array(sorted({n.on for n in notes if n.voice == v}))
        det = A.detect_onsets(stems[v].sum(axis=0), A.FLUX_WIN[v])
        t["blind_detection_in_mix_of_voice"] = A.match_onsets(det, sched)
        out[v] = t
        ok &= t["pass"]
    worst = max(out[v]["max_abs_err_ms"] for v in VOICES)
    return _gate(round(worst, 3), "|error| <= 2 ms", ok, per_voice=out)


# ------------------------------------------------------------------ roughness
SECTION_ORDER = ("S2", "S3", "S4", "S1")      # planned: event > aftermath > new > old


def roughness(notes, dry, master_y, gains, fade, sections) -> tuple[dict, dict]:
    r_dry = A.measured_roughness_per_gen(dry)
    r_master = A.measured_roughness_per_gen(master_y)
    r_model = A.roughness_per_gen(notes, gains, fade)
    plan = np.array(C.TENSION_PLAN)
    rho = {k: float(stats.spearmanr(A.per_bar(r), plan)[0])
           for k, r in (("dry_mix", r_dry), ("master", r_master), ("score_model", r_model))}
    sec = {k: float(r_dry[a:b].mean()) for k, (a, b) in sections.items()}
    order_ok = all(sec[a] > sec[b] for a, b in zip(SECTION_ORDER, SECTION_ORDER[1:]))
    # repetition: within the old equilibrium (bars 2-6) and the settled new one (bars 15-18),
    # no beat may exceed the median of its own beat position across those bars by > 50 %
    nbar = C.N_GENS // C.BAR_GENS
    beats = A.per_beat(r_dry)[:nbar * C.BAR_GENS // C.BEAT_GENS].reshape(
        nbar, C.BAR_GENS // C.BEAT_GENS)
    rep = {}
    for name, (b0, b1) in steady_bars(sections).items():
        blk = beats[b0:b1]
        dev = blk / np.median(blk, axis=0) - 1.0
        rep[name] = {"max_beat_excess": float(dev.max()), "max_abs_dev": float(np.abs(dev).max())}
    rep_ok = all(v["max_beat_excess"] <= 0.5 for v in rep.values())
    ok = rho["dry_mix"] >= 0.75 and order_ok and rep_ok
    # diagnostics (not gated): without the two fade bars, within the event region, and with
    # every frame's peaks normalised to unit power (roughness of the spectrum's shape only)
    nb = len(plan)
    bar_dry = A.per_bar(r_dry)
    e0, e1 = C.EVENT_GEN // C.BAR_GENS, -(-sections["S4"][0] // C.BAR_GENS)
    diag = {
        "rho_without_fade_bars": float(stats.spearmanr(bar_dry[1:nb - 1], plan[1:nb - 1])[0]),
        f"rho_bars_{e0 + 1}_{e1}": float(stats.spearmanr(bar_dry[e0:e1], plan[e0:e1])[0]),
        "rho_level_normalised": float(stats.spearmanr(
            A.per_bar(A.measured_roughness_per_gen(dry, normalise=True)), plan)[0]),
    }
    g = _gate(round(rho["dry_mix"], 4),
              "Spearman rho(bar roughness, plan) >= 0.75; S2 > S3 > S4 > S1; no beat > 1.5x "
              "its bar-position median in the steady bars of S1 and S4", ok,
              spearman=rho, diagnostics=diag, section_mean_dry=sec, section_order_pass=order_ok,
              repetition=rep, repetition_pass=rep_ok,
              per_bar_dry=A.per_bar(r_dry).round(5).tolist(), plan=list(plan))
    data = {"gen_dry": r_dry, "gen_master": r_master, "gen_model": r_model, "plan": plan}
    return g, data


def steady_bars(sections) -> dict:
    """Whole bars of the old equilibrium after the fade-in and before the event bar, and whole
    bars of the settled new one before the fade-out (bar indices, end exclusive)."""
    a0, a1 = C.FADE_IN_GENS[1] // C.BAR_GENS, C.EVENT_GEN // C.BAR_GENS
    b0, b1 = -(-sections["S4"][0] // C.BAR_GENS), C.FADE_OUT_GENS[0] // C.BAR_GENS
    return {f"bars_{a0 + 1}_{a1}": (a0, a1), f"bars_{b0 + 1}_{b1}": (b0, b1)}


# ------------------------------------------------------------------ synthesis invariants
def envelopes() -> dict:
    t = np.linspace(0.0, 1.0, 100001)
    q = dsp.quintic(t)
    d1 = np.gradient(q, t)
    d2 = np.gradient(d1, t)
    ref = t ** 3 * (t * (6 * t - 15) + 10)
    attacks = {"bars": C.BAR_ATTACK, "pad": C.PAD_CHIFF, "bass": C.BASS_ATTACK}
    releases = {"bars": C.BAR_RELEASE, "pad": C.PAD_RELEASE, "bass": C.BASS_RELEASE}
    ok_len = all(a >= 240 for a in attacks.values()) and all(r >= 480 for r in releases.values())
    ok_shape = (np.max(np.abs(q - ref)) < 1e-12 and abs(d1[0]) < 1e-3 and abs(d1[-1]) < 1e-3
                and abs(d2[1]) < 1e-2 and abs(d2[-2]) < 1e-2)
    return _gate({"attack_ms": {k: 1000 * v / C.FS for k, v in attacks.items()},
                  "release_ms": {k: 1000 * v / C.FS for k, v in releases.items()}},
                 "attack >= 5 ms, release >= 10 ms, C2 quintic ramp", ok_len and ok_shape,
                 quintic_end_slopes=[float(d1[0]), float(d1[-1])],
                 quintic_end_curvatures=[float(d2[1]), float(d2[-2])])


def band_limits(notes) -> dict:
    top = {
        "bars": max(fm for f in _distinct_pitches(notes, "bars") for fm, _, _ in V.bar_modes(f, 1.0)),
        "pad": max(float(V.pad_partials(f, 0.0)[0][-1]) for f in _distinct_pitches(notes, "pad")),
    }
    ok = top["bars"] < 20000.0 and top["pad"] < C.FS / 2
    return _gate({k: round(v, 2) for k, v in top.items()},
                 "additive / modal components below 20 kHz; bass saw PolyBLEP (alias gate)", ok)


def room_report() -> dict:
    meas = {}
    for ch in (0, 1):
        for fc, t in room.rt60_measured(room.impulse_response(ch)).items():
            meas.setdefault(fc, []).append(t)
    rows, ok = [], True
    for fc, target in zip(C.RT60_BANDS_HZ, C.RT60_S):
        m = float(np.mean(meas[fc]))
        rel = m / target - 1.0
        ok &= abs(rel) <= 0.15
        rows.append({"band_hz": fc, "stated_s": target, "measured_s": round(m, 3),
                     "rel_err": round(rel, 3)})
    return _gate(max(abs(r["rel_err"]) for r in rows), "T30-measured RT60 within 15 % of stated",
                 ok, bands=rows)


# ------------------------------------------------------------------ the whole audit
def run(wav_path: str, check_determinism: bool = True) -> tuple[dict, dict]:
    r = pipeline.render(None)
    auto, notes, stems = r["auto"], r["notes"], r["stems"]
    data_file = M.read_wav(wav_path)
    q = r["master_q"]
    if file_sha256(wav_path) != _sha_of_q(q):
        raise RuntimeError("in-process render does not match the file on disk; re-render first")

    g = {}
    g["determinism"] = (determinism(wav_path) if check_determinism else
                        {"value": file_sha256(wav_path), "limit": "SHA-256 identical across renders",
                         "pass": None, "skipped": True})
    finite = all(np.isfinite(r[k]).all() for k in ("dry", "wet", "mix", "master_float"))
    g["finite"] = _gate(bool(finite), "no NaN / Inf at any stage", finite)
    dur = data_file.shape[1] / C.FS
    g["duration"] = _gate(round(dur, 4), "60 s <= duration <= 120 s", 60.0 <= dur <= 120.0)
    dc = np.abs(data_file.mean(axis=1))
    g["dc_offset"] = _gate(float(dc.max()), "|mean| < 1e-4 per channel", dc.max() < 1e-4)
    lufs = M.integrated_loudness(data_file)
    g["loudness"] = _gate(round(lufs, 3), "-16 +/- 1 LUFS (BS.1770, gated)", abs(lufs + 16.0) <= 1.0)
    tp = M.true_peak_dbtp(data_file)
    g["true_peak"] = _gate(round(tp, 3), "<= -1.0 dBTP (4x oversampled)", tp <= C.TP_MAX_DBTP)
    qmax, qmin = int(q.max()), int(q.min())
    g["full_scale"] = _gate({"max_code": qmax, "min_code": qmin,
                             "sample_peak_dbfs": round(M.sample_peak_dbfs(data_file), 3)},
                            "no sample at +/- full scale (24-bit)",
                            qmax < (1 << 23) - 1 and qmin > -(1 << 23))

    all_on = np.array(sorted({n.on for n in notes}))
    clicks = {"master": A.click_scan(data_file, all_on)}
    for v in VOICES:
        exp = A.saw_reset_mask(notes, C.N_SAMPLES) if v == "bass" else None
        clicks[v] = A.click_scan(stems[v], np.array(sorted({n.on for n in notes if n.voice == v})),
                                 explained=exp)
    ok = all(c["pass"] for c in clicks.values())
    g["clicks"] = _gate(round(clicks["master"]["worst_ratio_outside_onsets"], 3),
                        "4 kHz HP residual <= 6x local RMS outside [-2, +10] ms of onsets "
                        "(master; and each stem alone, bass saw resets excepted)",
                        ok, per_signal=clicks)

    g["pitch"], g["alias"] = pitch_and_alias(notes, stems)
    g["onsets"] = onsets(notes, stems)
    g["roughness"], rough_data = roughness(notes, r["dry"], r["master_float"], r["gains"],
                                           r["fade"], auto["sections"])
    ml = A.mono_loss_db(data_file)
    g["mono_fold_down"] = _gate(round(ml, 3), "mono loses <= 3 dB", ml <= 3.0)
    tail = A.tail_report(data_file)
    g["reverb_tail"] = _gate(round(tail["last_above_minus60_s"], 3),
                             "50 ms RMS below -60 dBFS before the file ends", tail["pass"], **tail)
    frag = score.fragment_report(notes)
    g["fragments"] = _gate(len(frag["problems"]), "no fragments", frag["pass"], **frag)
    g["envelopes"] = envelopes()
    g["band_limits"] = band_limits(notes)
    g["room_rt60"] = room_report()

    sections = {k: {"start_s": C.gen_sample(a) / C.FS, "end_s": C.gen_sample(b) / C.FS,
                    "integrated_lufs": round(M.integrated_loudness(
                        data_file[:, C.gen_sample(a):C.gen_sample(b)]), 2)}
                for k, (a, b) in auto["sections"].items()}
    report = {
        "file": os.path.relpath(wav_path, ROOT),
        "format": {"sample_rate": C.FS, "bits": 24, "channels": 2, "samples": int(q.shape[1])},
        "all_pass": all(v["pass"] is True for v in g.values()),
        "complete": all(v["pass"] is not None for v in g.values()),
        "gates": g,
        "sections": sections,
        "master": {k: v for k, v in r["master_info"].items() if k != "iterations"},
        "stem_gains_db": {v: round(20 * np.log10(r["gains"][v]), 3) for v in VOICES},
        "note_counts": {v: sum(1 for n in notes if n.voice == v) for v in VOICES},
    }
    data = {"y": data_file, "notes": notes, "sections": auto["sections"], "rough": rough_data}
    return _jsonable(report), data


def _sha_of_q(q: np.ndarray) -> str:
    """Hash the WAV that write_wav would produce for q (soundfile output is deterministic)."""
    import io
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, (q.T.astype(np.int32) << 8), C.FS, subtype="PCM_24", format="WAV")
    return hashlib.sha256(buf.getvalue()).hexdigest()


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o
