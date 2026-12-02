"""The room, built from seeded noise only: a procedural impulse response and a noise floor."""
from __future__ import annotations

import numpy as np
from scipy import signal

from . import config as C
from . import dsp


def impulse_response(channel: int) -> np.ndarray:
    rng = np.random.default_rng([C.SEED, 100, channel])
    L = C.IR_LEN
    noise = rng.standard_normal(L)
    spec = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(L, 1.0 / C.FS)
    W = dsp.band_masks(freqs, C.RT60_BANDS_HZ)
    n = np.arange(L)
    t = np.maximum(n - C.IR_PREDELAY, 0) / C.FS
    h = np.zeros(L)
    for b, rt in enumerate(C.RT60_S):
        band = np.fft.irfft(spec * W[b], n=L)
        h += band * np.exp(-6.907755278982137 * t / rt)
    h *= np.where(n >= C.IR_PREDELAY, 1.0, 0.0) * dsp.rise(n - C.IR_PREDELAY, C.IR_BUILD)
    h *= dsp.fall(n, L, C.IR_FADE)
    return h / np.sqrt(np.sum(h * h))


def reverb(dry: np.ndarray) -> np.ndarray:
    """Wet signal, one decorrelated IR per channel, FFT convolution, scaled so that the wet RMS
    is WET_GAIN times the dry RMS."""
    wet = np.zeros_like(dry)
    for ch in range(dry.shape[0]):
        wet[ch] = signal.fftconvolve(dry[ch], impulse_response(ch), mode="full")[:dry.shape[1]]
    rd = np.sqrt(np.mean(dry ** 2))
    rw = np.sqrt(np.mean(wet ** 2))
    return wet * (C.WET_GAIN * rd / rw)


def noise_floor(n_samples: int = C.N_SAMPLES) -> np.ndarray:
    """Three seeded bands (rumble, air, hiss), independent per channel, quintic fades,
    scaled to NOISE_FLOOR_DBFS RMS."""
    out = np.zeros((2, n_samples))
    freqs = np.fft.rfftfreq(n_samples, 1.0 / C.FS)
    bands = ((30.0, 150.0, 1.0), (150.0, 3000.0, 0.45), (3000.0, 12000.0, 0.18))
    for ch in range(2):
        rng = np.random.default_rng([C.SEED, 200, ch])
        spec = np.fft.rfft(rng.standard_normal(n_samples))
        shaped = np.zeros_like(spec)
        for lo, hi, g in bands:
            lf = np.log2(np.maximum(freqs, 1.0))
            mid, half = 0.5 * (np.log2(lo) + np.log2(hi)), 0.5 * (np.log2(hi) - np.log2(lo))
            w = np.cos(0.5 * np.pi * np.clip((lf - mid) / (half * 1.25), -1, 1)) ** 2
            shaped += spec * w * g / np.sqrt(np.mean(w ** 2) + 1e-12)
        out[ch] = np.fft.irfft(shaped, n=n_samples)
    n = np.arange(n_samples)
    out *= dsp.rise(n, C.NOISE_FADE) * dsp.fall(n, n_samples, C.NOISE_FADE_OUT)
    rms = np.sqrt(np.mean(out[:, C.NOISE_FADE:-C.NOISE_FADE_OUT] ** 2))
    return out * (10 ** (C.NOISE_FLOOR_DBFS / 20.0) / rms)


def rt60_measured(h: np.ndarray, centers=C.RT60_BANDS_HZ) -> dict:
    """Schroeder backward integration per octave band, T30 extrapolated to 60 dB."""
    L = len(h)
    spec = np.fft.rfft(h)
    freqs = np.fft.rfftfreq(L, 1.0 / C.FS)
    W = dsp.band_masks(freqs, centers)
    out = {}
    for b, fc in enumerate(centers):
        hb = np.fft.irfft(spec * W[b], n=L)
        e = np.cumsum((hb ** 2)[::-1])[::-1]
        edc = 10 * np.log10(e / e[0] + 1e-30)
        i5 = np.argmax(edc <= -5.0)
        i35 = np.argmax(edc <= -35.0)
        if i35 <= i5:
            out[int(fc)] = None
            continue
        tt = np.arange(i5, i35) / C.FS
        slope = np.polyfit(tt, edc[i5:i35], 1)[0]
        out[int(fc)] = float(-60.0 / slope)
    return out
