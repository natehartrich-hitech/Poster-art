"""Stage 5: loudness (own ITU-R BS.1770 implementation), C1 soft limiter, true peak,
TPDF dither, 24-bit PCM."""
from __future__ import annotations

import numpy as np
from scipy import signal
import soundfile as sf

from . import config as C

# ITU-R BS.1770-4 K-weighting coefficients, specified for 48 kHz
_KW1_B = (1.53512485958697, -2.69169618940638, 1.19839281085285)
_KW1_A = (1.0, -1.69065929318241, 0.73248077421585)
_KW2_B = (1.0, -2.0, 1.0)
_KW2_A = (1.0, -1.99004745483398, 0.99007225036621)


def k_weight(x: np.ndarray) -> np.ndarray:
    assert C.FS == 48_000
    return signal.lfilter(_KW2_B, _KW2_A, signal.lfilter(_KW1_B, _KW1_A, x, axis=-1), axis=-1)


def _block_powers(x: np.ndarray, block: int, step: int) -> np.ndarray:
    """Per-block channel-summed mean square of the K-weighted signal (channel weights 1.0)."""
    y = k_weight(np.atleast_2d(x))
    sq = np.cumsum(np.concatenate([np.zeros((y.shape[0], 1)), y * y], axis=1), axis=1)
    starts = np.arange(0, y.shape[1] - block + 1, step)
    z = (sq[:, starts + block] - sq[:, starts]) / block
    return z.sum(axis=0)


def integrated_loudness(x: np.ndarray) -> float:
    p = _block_powers(x, int(0.4 * C.FS), int(0.1 * C.FS))
    lk = -0.691 + 10 * np.log10(np.maximum(p, 1e-30))
    abs_gated = p[lk > -70.0]
    if len(abs_gated) == 0:
        return -np.inf
    rel = -0.691 + 10 * np.log10(np.mean(abs_gated)) - 10.0
    final = p[(lk > -70.0) & (lk > rel)]
    return float(-0.691 + 10 * np.log10(np.mean(final)))


def loudness_curve(x: np.ndarray, window_s: float, hop_s: float = 0.1):
    """Ungated loudness in sliding windows (momentary = 0.4 s, short-term = 3 s).
    Returns (window centre times in s, LUFS)."""
    block, step = int(window_s * C.FS), int(hop_s * C.FS)
    p = _block_powers(x, block, step)
    t = (np.arange(len(p)) * step + block / 2) / C.FS
    return t, -0.691 + 10 * np.log10(np.maximum(p, 1e-30))


# 4x oversampling interpolator: 385-tap Kaiser-windowed sinc (96 taps per phase).
# resample_poly multiplies a supplied FIR by `up` itself, so the prototype has unit DC gain.
_TP_FIR = signal.firwin(385, 1.0 / 4.0, window=("kaiser", 12.0))


def true_peak_dbtp(x: np.ndarray) -> float:
    y = signal.resample_poly(np.atleast_2d(x), 4, 1, axis=-1, window=_TP_FIR)
    return float(20 * np.log10(np.max(np.abs(y)) + 1e-30))


def sample_peak_dbfs(x: np.ndarray) -> float:
    return float(20 * np.log10(np.max(np.abs(x)) + 1e-30))


def soft_limit(x: np.ndarray, knee: float = C.LIMIT_KNEE, ceil: float = C.LIMIT_CEIL) -> np.ndarray:
    """Linear for |x| <= knee; above, knee + (ceil-knee) * tanh((|x|-knee)/(ceil-knee)).
    Value and slope (1) match at the knee, so the curve is C1; |y| < ceil always."""
    a = np.abs(x)
    span = ceil - knee
    y = np.where(a <= knee, a, knee + span * np.tanh((a - knee) / span))
    return np.sign(x) * y


LIMIT_OS = 4     # the limiter runs 4x oversampled, so its harmonics cannot alias


def _up(x: np.ndarray) -> np.ndarray:
    return signal.resample_poly(x, LIMIT_OS, 1, axis=-1, window=_TP_FIR)


def _down(x: np.ndarray) -> np.ndarray:
    return signal.resample_poly(x, 1, LIMIT_OS, axis=-1, window=_TP_FIR)


def master(mix: np.ndarray, floor: np.ndarray) -> tuple[np.ndarray, dict]:
    """Find the pre-gain that lands the limited master on TARGET_LUFS, then pull the limiter's
    ceiling down until the 4x true peak clears TP_MAX_DBTP. The soft limiter is applied at 4x
    the sample rate (upsampling is linear, so mix and floor are upsampled once)."""
    ceil = C.LIMIT_CEIL
    knee = C.LIMIT_KNEE
    log = []
    mix4, floor4 = _up(mix), _up(floor)
    for _ in range(12):
        g = 10 ** ((C.TARGET_LUFS - integrated_loudness(mix)) / 20.0)
        for _ in range(8):
            y = _down(soft_limit(g * mix4 + floor4, knee, ceil))
            err = C.TARGET_LUFS - integrated_loudness(y)
            if abs(err) < 0.02:
                break
            g *= 10 ** (err / 20.0)
        tp = true_peak_dbtp(y)
        log.append({"ceil": ceil, "knee": knee, "pre_gain_db": 20 * np.log10(g), "tp": tp,
                    "lufs": integrated_loudness(y)})
        if tp <= C.TP_MAX_DBTP - 0.05:
            break
        ceil *= 10 ** ((C.TP_MAX_DBTP - 0.1 - tp) / 20.0)
        knee = min(knee, 0.85 * ceil)
    a = np.abs(g * mix + floor)
    lin = g * mix + floor
    info = {
        "oversampling": LIMIT_OS,
        "limiter_error_rms_dbfs": float(10 * np.log10(np.mean((y - lin) ** 2) + 1e-30)),
        "pre_gain_db": float(20 * np.log10(g)),
        "limiter_knee": knee, "limiter_ceiling": ceil,
        "samples_above_knee_pct": float(100.0 * np.mean(a > knee)),
        "max_gain_reduction_db": float(20 * np.log10(np.max(a) / np.max(np.abs(y)))),
        "iterations": log,
    }
    return y, info


LSB = 1.0 / (1 << 23)


def dither_quantise(x: np.ndarray) -> np.ndarray:
    """Seeded TPDF dither (+/-1 LSB triangular) then rounding to signed 24-bit integers."""
    rng = np.random.default_rng([C.SEED, 300])
    d = rng.uniform(0.0, 1.0, x.shape) - rng.uniform(0.0, 1.0, x.shape)
    q = np.round(x / LSB + d)
    return np.clip(q, -(1 << 23), (1 << 23) - 1).astype(np.int32)


def write_wav(path: str, q24: np.ndarray) -> None:
    """q24: (2, n) signed 24-bit integers. soundfile takes the top 24 bits of int32."""
    sf.write(path, (q24.T.astype(np.int32) << 8), C.FS, subtype="PCM_24", format="WAV")


def read_wav(path: str) -> np.ndarray:
    data, fs = sf.read(path, dtype="int32", always_2d=True)
    assert fs == C.FS
    return (data.T >> 8).astype(np.float64) * LSB
