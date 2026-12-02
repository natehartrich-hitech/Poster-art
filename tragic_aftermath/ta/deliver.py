"""Delivery encodes of the master WAV, with libsndfile (via soundfile) only:
a lossless 24-bit FLAC and a highest-quality VBR MP3, each decoded back and checked."""
from __future__ import annotations

import os

import numpy as np
import soundfile as sf

from . import config as C
from . import master as M

TITLE = "Tragic Aftermath"


def _write(path: str, data: np.ndarray, **kw) -> None:
    with sf.SoundFile(path, "w", samplerate=C.FS, channels=data.shape[1], **kw) as f:
        try:
            f.title = TITLE
        except Exception:     # not every container takes a title tag
            pass
        f.write(data)


def encode(wav: str, flac: str, mp3: str) -> dict:
    pcm, fs = sf.read(wav, dtype="int32", always_2d=True)
    assert fs == C.FS

    # FLAC: the same 24-bit integers, maximum compression effort (lossless either way)
    _write(flac, pcm, format="FLAC", subtype="PCM_24", compression_level=1.0)
    back, _ = sf.read(flac, dtype="int32", always_2d=True)

    # MP3: MPEG-1 Layer III, LAME variable bitrate at its highest quality setting
    _write(mp3, pcm.astype(np.float64) / 2.0 ** 31, format="MP3", subtype="MPEG_LAYER_III",
           bitrate_mode="VARIABLE", compression_level=0.0)
    dec, _ = sf.read(mp3, dtype="float64", always_2d=True)
    src = M.read_wav(wav)
    dur = pcm.shape[0] / C.FS
    lufs_src = M.integrated_loudness(src)
    report = {
        "flac": {"bytes": os.path.getsize(flac), "bit_identical_to_wav": bool(np.array_equal(back, pcm))},
        "mp3": {
            "bytes": os.path.getsize(mp3),
            "mean_kbps": os.path.getsize(mp3) * 8 / dur / 1000.0,
            "decoded_samples_match": dec.shape[0] == pcm.shape[0],
            "decoded_true_peak_dbtp": M.true_peak_dbtp(dec.T),
            "decoded_lufs": M.integrated_loudness(dec.T),
            "lufs_change_lu": M.integrated_loudness(dec.T) - lufs_src,
        },
    }
    m = report["mp3"]
    report["pass"] = bool(report["flac"]["bit_identical_to_wav"] and m["decoded_samples_match"]
                          and m["decoded_true_peak_dbtp"] <= C.TP_MAX_DBTP
                          and abs(m["lufs_change_lu"]) <= 0.1)
    return report
