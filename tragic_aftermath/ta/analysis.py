"""Acoustic verification: YIN pitch, spectral-flux onsets, sensory roughness, alias purity,
click detection, mono fold-down, reverb tail."""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d, maximum_filter1d

from . import config as C
from . import master as M
from . import voices as V
from .dsp import quintic as quintic_np


# ------------------------------------------------------------------ pitch (YIN)
def _diff_function(x: np.ndarray, W: int, tmax: int) -> np.ndarray:
    """d(tau) = sum_{j<W} (x[j] - x[j+tau])^2 for tau in [0, tmax)."""
    a = x[:W]
    b = x[:W + tmax]
    n = 1 << int(np.ceil(np.log2(W + tmax + W)))
    r = np.fft.irfft(np.conj(np.fft.rfft(a, n)) * np.fft.rfft(b, n), n)[:tmax]
    cs = np.concatenate([[0.0], np.cumsum(b * b)])
    e0 = cs[W]
    et = cs[np.arange(tmax) + W] - cs[np.arange(tmax)]
    return np.maximum(e0 + et - 2.0 * r, 0.0)


def _parabola(y: np.ndarray, i: int) -> float:
    if i <= 0 or i >= len(y) - 1:
        return float(i)
    a, b, c = y[i - 1], y[i], y[i + 1]
    den = a - 2 * b + c
    return float(i) if den == 0 else i + 0.5 * (a - c) / den


def yin(x: np.ndarray, fmin: float, fmax: float, thresh: float = 0.10) -> float:
    """YIN (de Cheveigne & Kawahara 2002): difference function, cumulative-mean normalisation,
    absolute threshold, parabolic interpolation. The period is then refined on the dip nearest
    m periods (m*tau ~ 2/3 of the analysis lag range) to shrink interpolation error by 1/m."""
    tmax = int(C.FS / fmin) * 6
    W = len(x) - tmax
    assert W > 2 * int(C.FS / fmin), "frame too short"
    d = _diff_function(x, W, tmax)
    cm = np.ones_like(d)
    cs = np.cumsum(d[1:])
    cm[1:] = d[1:] * np.arange(1, len(d)) / np.maximum(cs, 1e-30)
    tmin = max(2, int(C.FS / fmax))
    lim = int(C.FS / fmin) + 2
    cand = np.nonzero(cm[tmin:lim] < thresh)[0]
    if len(cand):
        i = tmin + cand[0]
        while i + 1 < lim and cm[i + 1] < cm[i]:
            i += 1
    else:
        i = tmin + int(np.argmin(cm[tmin:lim]))
    tau1 = _parabola(d, i)
    m = max(1, int((0.66 * tmax) // tau1))
    c = int(round(m * tau1))
    lo, hi = max(1, c - 4), min(tmax - 1, c + 5)
    j = lo + int(np.argmin(d[lo:hi]))
    tau_m = _parabola(d, j)
    return C.FS * m / tau_m


def cents(f: float, ref: float) -> float:
    return 1200.0 * np.log2(f / ref)


# ------------------------------------------------------------------ onsets (spectral flux)
FLUX_HOP = 8            # 0.17 ms
FLUX_WIN = {"bars": 512, "pad": 1024, "bass": 2048}   # >= 3 periods of each voice's lowest note
FLUX_FOOT = 0.10        # onset = foot of the rise: first frame above baseline + 10 % of the step


def spectral_flux(x: np.ndarray, win: int, window: str = "hann") -> tuple[np.ndarray, np.ndarray]:
    """Half-wave-rectified frame-to-frame increase of the STFT magnitude, summed over bins.
    Frames are time-stamped at their leading edge (newest sample), so a note's energy starts
    to raise the flux at the note's own onset. Returns (timestamp in samples, flux)."""
    if window == "edge":
        # smooth (quintic) on the old side, steep (0.5 ms) on the newest samples
        n = np.arange(win)
        m = int(0.0005 * C.FS)
        w = quintic_np(n / (win - m)) * quintic_np((win - 1 - n) / m)
    else:
        w = signal.get_window(window, win)
    n_frames = 1 + (len(x) - win) // FLUX_HOP
    flux = np.zeros(n_frames)
    prev = None
    chunk = max(1, 4_000_000 // win)
    for s in range(0, n_frames, chunk):
        idx = np.arange(win)[None, :] + FLUX_HOP * np.arange(s, min(n_frames, s + chunk))[:, None]
        mag = np.abs(np.fft.rfft(x[idx] * w, axis=1))
        first = mag[:1] if prev is None else prev[None, :]
        mag_prev = np.vstack([first, mag[:-1]])
        flux[s:s + len(mag)] = np.sum(np.maximum(mag - mag_prev, 0.0), axis=1)
        prev = mag[-1]
    stamps = FLUX_HOP * np.arange(n_frames) + win - 1
    return stamps.astype(float), flux


def detect_onsets(x: np.ndarray, win: int, min_gap_s: float = 0.2, rel_local: float = 0.12) -> np.ndarray:
    """1) smooth the flux over 10 ms and keep local maxima that are the largest within +/-min_gap
    and exceed rel_local x the largest flux within +/-2 s (so quiet passages are still heard);
    2) walk back from each peak to the foot of its rise: the last frame at or below
    baseline + FLUX_FOOT * (peak - baseline), the baseline being the median flux 30-60 ms earlier."""
    stamps, flux = spectral_flux(x, win, "hann")
    sm = uniform_filter1d(flux, size=max(1, int(0.010 * C.FS / FLUX_HOP)), mode="nearest")
    # localisation runs on a flux whose window has a 0.5 ms leading edge: an entering note then
    # raises the flux with its own envelope instead of the window's slow Hann taper
    _, flux = spectral_flux(x, win, "edge")
    flux = uniform_filter1d(flux, size=3, mode="nearest")
    gap = int(min_gap_s * C.FS / FLUX_HOP)
    loc = maximum_filter1d(sm, size=2 * gap + 1, mode="nearest")
    wide = maximum_filter1d(sm, size=2 * int(2.0 * C.FS / FLUX_HOP) + 1, mode="nearest")
    floor = 1e-6 * sm.max()
    peaks = np.nonzero((sm == loc) & (sm > rel_local * wide) & (sm > floor))[0]
    out = []
    b0, b1 = int(0.060 * C.FS / FLUX_HOP), int(0.030 * C.FS / FLUX_HOP)
    for p in peaks:
        # the raw-flux maximum near the smoothed peak
        lo = max(0, p - int(0.01 * C.FS / FLUX_HOP))
        q = lo + int(np.argmax(flux[lo:p + int(0.01 * C.FS / FLUX_HOP) + 1]))
        base = float(np.percentile(flux[max(0, q - b0):max(1, q - b1)], 95))
        lvl = base + FLUX_FOOT * (flux[q] - base)
        i = q
        while i > 0 and flux[i - 1] > lvl and q - i < gap:
            i -= 1
        # interpolate the crossing between frames i-1 and i
        if i > 0 and flux[i] != flux[i - 1]:
            frac = (lvl - flux[i - 1]) / (flux[i] - flux[i - 1])
            out.append(stamps[i - 1] + frac * FLUX_HOP)
        else:
            out.append(stamps[i])
    return np.array(out)


def match_onsets(detected: np.ndarray, scheduled: np.ndarray, tol_s: float = 0.030) -> dict:
    """Recall / precision of the blind detector: a detection within tol_s of a scheduled onset
    counts as a hit."""
    hits = sum(1 for s in scheduled if len(detected) and np.min(np.abs(detected - s)) <= tol_s * C.FS)
    used = sum(1 for d in detected if np.min(np.abs(scheduled - d)) <= tol_s * C.FS)
    return {"scheduled": int(len(scheduled)), "detected": int(len(detected)),
            "recall": hits / max(1, len(scheduled)), "precision": used / max(1, len(detected))}


# Placement timing. Each scheduled onset is re-rendered solo through the stem's own code path
# (same sample positions, same seeds). Its onset is the foot of the spectral-flux rise: the
# frame (stamped at its leading edge) where the cumulative positive flux reaches ONSET_RISE of
# its value once the window has fully entered the note and the attack is over.
# The same detector is run on a reference switched on at a known sample with the voice's
# *nominal* attack (the 5 ms quintic; for the pad its chiff + swell): an ideal sinusoid at the
# note's lowest frequency, except for the bass, where it is the note's own unfiltered PolyBLEP saw
# with the same start phase (where the saw's first reset falls moves the flux foot by up to ~2 ms,
# a property of the waveform, not of placement). error = (note foot - s) - (reference foot - s_ref).
# This removes the detector's window delay and the slow start of a quintic ramp, but not the
# synthesis (resonator build-up, filter group delay) or the placement. The step-only figure
# (sinusoid reference with no attack ramp) is reported as well.
ONSET_RISE = 0.10
TIMING_HOP = 4
TIMING_WIN = 128         # 2.7 ms Hann: solo notes have nothing to mask them


def _flux_foot(x: np.ndarray, s: int, win: int = TIMING_WIN) -> float:
    a = s - int(0.050 * C.FS)
    seg = x[a:s + int(0.060 * C.FS) + win]
    w = signal.get_window("hann", win)
    nf = 1 + (len(seg) - win) // TIMING_HOP
    idx = np.arange(win)[None, :] + TIMING_HOP * np.arange(nf)[:, None]
    mag = np.abs(np.fft.rfft(seg[idx] * w, axis=1))
    flux = np.concatenate([[0.0], np.sum(np.maximum(np.diff(mag, axis=0), 0.0), axis=1)])
    cum = np.cumsum(flux)
    stamps = a + TIMING_HOP * np.arange(nf) + win - 1
    ref = cum[np.searchsorted(stamps, s + win + int(0.006 * C.FS))]
    lvl = ONSET_RISE * ref
    j = int(np.argmax(cum >= lvl))
    frac = (lvl - cum[j - 1]) / (cum[j] - cum[j - 1]) if j > 0 and cum[j] != cum[j - 1] else 0.0
    return stamps[j - 1] + frac * TIMING_HOP if j > 0 else float(stamps[j])


def nominal_attack(voice: str, n: np.ndarray) -> np.ndarray:
    from . import dsp
    if voice == "pad":
        return (C.PAD_CHIFF_LEVEL * dsp.rise(n, C.PAD_CHIFF)
                + (1 - C.PAD_CHIFF_LEVEL) * dsp.rise(n, C.PAD_SWELL))
    return dsp.rise(n, C.BAR_ATTACK if voice == "bars" else C.BASS_ATTACK)


def reference_latency(f: float, voice: str | None, phase0: float | None = None) -> float:
    """Foot delay of the detector on a reference switched on at a known sample with the voice's
    nominal attack (voice=None: an instantaneous step). The reference is a sinusoid, or with
    phase0 the voice's own PolyBLEP saw (unfiltered) starting at that phase."""
    from . import dsp
    s = int(0.2 * C.FS)
    n = np.arange(s + int(0.2 * C.FS))
    m = np.maximum(n - s, 0)
    env = np.where(n >= s, 1.0, 0.0) if voice is None else nominal_attack(voice, m) * (n >= s)
    osc = np.sin(2 * np.pi * f * m / C.FS) if phase0 is None else dsp.polyblep_saw(m, f, phase0)
    return _flux_foot(env * osc, s) - s


def onset_timing(notes, voice: str) -> dict:
    onsets = sorted({n.on for n in notes if n.voice == voice})
    errs, raw = [], []
    worst = None
    vnotes = [n for n in notes if n.voice == voice]
    for s in onsets:
        idx = [i for i, n in enumerate(vnotes) if n.on == s]
        x = V.render_stem(voice, notes, only_onsets={s}).sum(axis=0)
        i0 = min(idx, key=lambda i: vnotes[i].hz)
        f = vnotes[i0].hz
        ph0 = C.BASS_PHASE0 if voice == "bass" else None
        foot = _flux_foot(x, s)
        e = (foot - reference_latency(f, voice, ph0) - s) / C.FS
        raw.append((foot - reference_latency(f, None) - s) / C.FS)
        errs.append(e)
        if worst is None or abs(e) > abs(worst[1]):
            worst = (s / C.FS, e)
    errs, raw = np.array(errs), np.array(raw)
    return {
        "onsets": len(onsets),
        "max_abs_err_ms": float(1000 * np.max(np.abs(errs))),
        "mean_err_ms": float(1000 * np.mean(errs)),
        "worst_at_s": worst[0],
        "step_reference_max_ms": float(1000 * np.max(raw)),
        "step_reference_mean_ms": float(1000 * np.mean(raw)),
        "pass": bool(np.max(np.abs(errs)) <= 0.002),
    }


# ------------------------------------------------------------------ sensory roughness
def bark(f):
    f = np.asarray(f, dtype=float)
    return 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)


def plomp_levelt(dz):
    """Plomp-Levelt dissonance curve on a Bark axis (Parncutt's form), peak 1 at 0.25 Bark."""
    y = np.abs(dz) / 0.25
    return (np.e * y * np.exp(-y)) ** 2


def roughness(freqs: np.ndarray, amps: np.ndarray) -> float:
    if len(freqs) < 2:
        return 0.0
    z = bark(freqs)
    a = np.asarray(amps, dtype=float)
    dz = z[:, None] - z[None, :]
    R = np.outer(a, a) * plomp_levelt(dz)
    return float(np.sum(np.triu(R, 1)))


def _bass_lp_gain(f, fc):
    # magnitude of a 4th-order Butterworth low-pass (the two cascaded SVFs)
    return 1.0 / np.sqrt(1.0 + (f / fc) ** 8)


def spectrum_at(notes, t_sample: int, gains: dict, fade: np.ndarray, partials: bool = True):
    """Model the (frequency, amplitude) components sounding at sample t from the score and the
    synthesis definitions (not from the audio)."""
    fr, am = [], []
    g_fade = float(fade[t_sample])
    for n in notes:
        if not (n.on <= t_sample < n.off):
            continue
        tau = (t_sample - n.on) / C.FS
        if n.voice == "bars":
            lvl = V.bar_level(n.hz, n.vel) * gains["bars"]
            modes = V.bar_modes(n.hz, n.vel)
            for (fm, t60, a) in (modes if partials else modes[:1]):
                fr.append(fm)
                am.append(lvl * a * np.exp(-6.9078 * tau / t60))
        elif n.voice == "pad":
            freqs, amps = V.pad_partials(n.hz, n.vel)
            k = 6 if partials else 1
            env = min(1.0, C.PAD_CHIFF_LEVEL + (1 - C.PAD_CHIFF_LEVEL) * min(1.0, tau / (C.PAD_SWELL / C.FS)))
            lvl = V.pad_level(n.hz, n.vel) * gains["pad"] * env
            fr.extend(freqs[:k])
            am.extend(lvl * amps[:k] / np.sqrt(2.0))
        else:
            fc, _, level = V.bass_params(n.vel)
            k = np.arange(1, 9 if partials else 2)
            fr.extend(n.hz * k)
            am.extend(gains["bass"] * level * (2.0 / np.pi) / k * _bass_lp_gain(n.hz * k, fc))
    return np.array(fr), np.array(am) * g_fade


def roughness_per_gen(notes, gains, fade, partials=True) -> np.ndarray:
    out = np.zeros(C.N_GENS)
    for t in range(C.N_GENS):
        mid = C.gen_sample(t) + C.GEN // 2
        f, a = spectrum_at(notes, mid, gains, fade, partials)
        out[t] = roughness(f, a)
    return out


def spectral_peaks(seg: np.ndarray, floor_db: float = -60.0) -> tuple[np.ndarray, np.ndarray]:
    """Sinusoidal peaks of one frame: Blackman-Harris window, local maxima within floor_db of the
    frame maximum, quadratic interpolation of log magnitude. Amplitudes are sinusoid amplitudes."""
    N = len(seg)
    w = signal.windows.blackmanharris(N)
    mag = np.abs(np.fft.rfft(seg * w)) / (np.sum(w) / 2.0)
    db = 20 * np.log10(mag + 1e-30)
    top = db.max()
    k = np.nonzero((db[1:-1] > db[:-2]) & (db[1:-1] >= db[2:]) & (db[1:-1] > top + floor_db))[0] + 1
    a, b, c = db[k - 1], db[k], db[k + 1]
    d = 0.5 * (a - c) / (a - 2 * b + c)
    freqs = (k + d) * C.FS / N
    amps = 10 ** ((b - 0.25 * (a - c) * d) / 20.0)
    keep = (freqs > 20.0) & (freqs < 20000.0)
    return freqs[keep], amps[keep]


def measured_roughness_per_gen(x: np.ndarray, normalise: bool = False) -> np.ndarray:
    """Roughness measured from audio: for each generation (eighth note), peaks of the mono sum
    over the generation's 0.45 s, then the Bark-domain Plomp-Levelt sum over all peak pairs.
    normalise=True scales each frame's peaks to unit power first (level-independent)."""
    m = np.atleast_2d(x).mean(axis=0)
    out = np.zeros(C.N_GENS)
    for t in range(C.N_GENS):
        a = C.gen_sample(t)
        f, amp = spectral_peaks(m[a:a + C.GEN])
        if normalise and len(amp):
            amp = amp / np.sqrt(np.sum(amp * amp))
        out[t] = roughness(f, amp)
    return out


def per_beat(r_gen: np.ndarray) -> np.ndarray:
    """Means over whole beats (a trailing partial beat, the final ringing downbeat, is dropped)."""
    n = len(r_gen) // C.BEAT_GENS * C.BEAT_GENS
    return r_gen[:n].reshape(-1, C.BEAT_GENS).mean(axis=1)


def per_bar(r_gen: np.ndarray) -> np.ndarray:
    """Means over whole bars (a trailing partial bar is dropped)."""
    n = len(r_gen) // C.BAR_GENS * C.BAR_GENS
    return r_gen[:n].reshape(-1, C.BAR_GENS).mean(axis=1)


# ------------------------------------------------------------------ alias / inharmonic energy
def harmonic_purity_db(x: np.ndarray, f0: float, t0: float, dur: float) -> float:
    """Energy within +/-(4 bins, 5 Hz) of the harmonics k*f0 divided by all other energy
    between 20 Hz and Nyquist, using a 4-term Blackman-Harris window (-92 dB side lobes)."""
    a = int(t0 * C.FS)
    N = int(dur * C.FS)
    seg = x[a:a + N] * signal.windows.blackmanharris(N)
    P = np.abs(np.fft.rfft(seg)) ** 2
    f = np.fft.rfftfreq(N, 1.0 / C.FS)
    df = f[1]
    tol = max(5.0, 4 * df)
    k = np.round(f / f0)
    harm = (k >= 1) & (np.abs(f - k * f0) <= tol)
    band = f >= 20.0
    h = P[harm & band].sum()
    o = P[~harm & band].sum()
    return float(10 * np.log10(h / max(o, 1e-300)))


# ------------------------------------------------------------------ clicks
def click_scan(x: np.ndarray, onsets: np.ndarray, before_s=0.002, after_s=0.010,
               explained: np.ndarray | None = None) -> dict:
    """4 kHz high-passed residual (4th-order Butterworth, zero phase); flag samples above 6x the
    local (20 ms) RMS of that residual that are not within [-2 ms, +10 ms] of a scheduled onset.
    The local RMS is floored at one 24-bit LSB. `explained` marks samples where the waveform itself has an edge by construction (the bass
    saw's resets); flags there are counted separately and do not fail the scan."""
    sos = signal.butter(4, 4000.0, btype="highpass", fs=C.FS, output="sos")
    flagged_total, unexplained = 0, 0
    worst = 0.0
    times = []
    allowed = np.zeros(x.shape[-1], dtype=bool)
    b, a = int(before_s * C.FS), int(after_s * C.FS)
    for s in onsets:
        allowed[max(0, int(s) - b):int(s) + a] = True
    exp = np.zeros_like(allowed) if explained is None else explained
    for ch in np.atleast_2d(x):
        r = signal.sosfiltfilt(sos, ch)
        ms = np.maximum(uniform_filter1d(r * r, size=int(0.02 * C.FS), mode="nearest"), 0.0)
        # local RMS floored at one 24-bit LSB: nothing smaller survives quantisation, and the
        # running-sum mean square is not accurate below ~1e-9 after loud passages
        ratio = np.abs(r) / np.maximum(np.sqrt(ms), M.LSB)
        bad = (ratio > 6.0) & ~allowed
        flagged_total += int(bad.sum())
        ub = bad & ~exp
        unexplained += int(ub.sum())
        if ub.any():
            times.extend((np.nonzero(ub)[0][:10] / C.FS).tolist())
        worst = max(worst, float(np.max(np.where(allowed | exp, 0.0, ratio))))
    out = {"flagged": unexplained, "worst_ratio_outside_onsets": worst,
           "first_flag_times_s": times[:10], "pass": unexplained == 0}
    if explained is not None:
        out["flagged_at_oscillator_resets"] = flagged_total - unexplained
        out["reset_mask_coverage"] = float(exp.mean())
    return out


def saw_reset_mask(notes, n_samples: int, tol: int = 12) -> np.ndarray:
    """True within +/-tol samples (0.25 ms) of every reset of every bass note's sawtooth, computed
    from the score (frequency, onset) and the fixed start phase."""
    m = np.zeros(n_samples, dtype=bool)
    for n in notes:
        if n.voice != "bass":
            continue
        P = C.FS / n.hz
        k = np.arange(1, int((n.off - n.on) / P) + 2)
        t = np.round(n.on + (k - C.BASS_PHASE0) * P).astype(int)
        t = t[t < n.off]
        for d in range(-tol, tol + 1):
            m[np.clip(t + d, 0, n_samples - 1)] = True
    return m


# ------------------------------------------------------------------ misc master checks
def mono_loss_db(x: np.ndarray) -> float:
    m = 0.5 * (x[0] + x[1])
    return M.integrated_loudness(x) - M.integrated_loudness(np.vstack([m, m]))


def tail_report(x: np.ndarray) -> dict:
    """Short-term (50 ms) RMS; when it last exceeds -60 dBFS, and the level of the final 50 ms."""
    win = int(0.05 * C.FS)
    p = uniform_filter1d(np.max(x * x, axis=0), size=win, mode="nearest")
    db = 10 * np.log10(p + 1e-30)
    above = np.nonzero(db > -60.0)[0]
    last = above[-1] / C.FS if len(above) else 0.0
    end = x[:, -win:]
    return {"last_above_minus60_s": float(last), "file_end_s": x.shape[1] / C.FS,
            "final_50ms_peak_dbfs": float(20 * np.log10(np.max(np.abs(end)) + 1e-30)),
            "pass": bool(last < x.shape[1] / C.FS - 0.25)}
