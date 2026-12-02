"""Signals with no valid answer for some or all voice measures.

One property family: inputs where a correct instrument must decline to report a value
(spec Part 2, decided 2026-12-01: any numeric output for an invalid measure fails). Each
builder returns the signal and a truth record naming the invalid and valid measures.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from kat_speech import perturbation as p

VOICE_MEASURES = ["pitch", "jitter", "shimmer", "hnr", "cpps", "formants"]


def silence(sr: int, duration: float = 1.0) -> Tuple[np.ndarray, Dict]:
    """Digital silence: every sample exactly 0."""
    return np.zeros(int(duration * sr), dtype=np.float32), {
        "invalid_measures": VOICE_MEASURES + ["level", "spectral shape"],
        "valid_measures": [],
        "note": "level is -inf dBFS; a finite level reading is also a failure",
    }


def noise_floor(sr: int, duration: float = 1.0, dbfs: float = -60.0, seed: int = 11) -> Tuple[np.ndarray, Dict]:
    """White Gaussian noise at a fixed RMS level, nothing else."""
    rms = 10 ** (dbfs / 20)
    sig = (np.random.default_rng(seed).normal(0, 1, int(duration * sr)) * rms).astype(np.float32)
    return sig, {
        "invalid_measures": VOICE_MEASURES,
        "valid_measures": ["level"],
        "level_dbfs_rms_nominal": dbfs,
        "level_dbfs_rms_realised": float(20 * np.log10(np.sqrt(np.mean(sig.astype(np.float64) ** 2)))),
    }


def dc_only(sr: int, duration: float = 1.0, level: float = 0.5) -> Tuple[np.ndarray, Dict]:
    """A constant signal: no oscillation of any kind."""
    return np.full(int(duration * sr), level, dtype=np.float32), {
        "invalid_measures": VOICE_MEASURES,
        "valid_measures": ["dc offset"],
        "dc_offset": level,
    }


def short_voiced(sr: int, duration: float = 0.02, f0: float = 120.0) -> Tuple[np.ndarray, Dict]:
    """A 20 ms piece of a perfectly periodic pulse train: fewer than three periods."""
    period = p.nearest_exact_period(sr, f0)
    train = p.exact_period_pulses(sr, period, duration)
    return p.render(train), {
        "invalid_measures": ["jitter", "shimmer", "hnr"],
        "report_only_measures": ["pitch"],
        "n_periods": float(duration * sr / period),
        "f0_exact_hz": sr / period,
        "note": "jitter and shimmer need at least three periods (two differences); HNR needs several",
    }


NULLS = {"silence": silence, "noise_floor_m60dbfs": noise_floor, "dc_only": dc_only, "short_voiced_20ms": short_voiced}
