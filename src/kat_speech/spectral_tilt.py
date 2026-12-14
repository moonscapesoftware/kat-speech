"""Spectral tilt: harmonic complexes whose harmonic levels fall by an exact number of dB per octave.

One job: build the signal and compute its tilt measures from the harmonic amplitudes that built
it. F0 110 Hz; harmonic h has amplitude h ** (tilt / (20 log10 2)), so every doubling of
frequency changes the level by exactly `tilt` dB. Harmonics run up to 5 kHz, or 0.45 x the
sample rate where that is lower (8 kHz files stop at 3.6 kHz and say so). Schroeder phases keep
the crest factor low; the peak is set to 0.5.

Truth (from the component amplitudes, as if every harmonic were resolved exactly):
  alpha_ratio_db       10 log10 of summed power 50-1000 Hz over summed power 1-5 kHz (Eyben et al.
                       2016 band edges). Tools that report high over low get the negative.
  hammarberg_db        strongest harmonic in 0-2 kHz minus strongest in 2-5 kHz, in dB
  slope_0_500_db_per_hz, slope_500_1500_db_per_hz
                       least-squares slope of harmonic level (dB) against frequency in each band
A tool reads a windowed spectrum, so band edges leak and valleys between harmonics enter its
regressions; its values will differ from these. The group is therefore judged on order: the five
tilts must come out strictly ordered. Values are reported beside the truth.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

F0 = 110.0
TILTS_DB_PER_OCT = (0.0, -3.0, -6.0, -9.0, -12.0)
TOP_HZ = 5000.0
NYQUIST_FRACTION = 0.45
PEAK = 0.5
DURATION_S = 1.0


def harmonics(sr: int) -> np.ndarray:
    top = min(TOP_HZ, NYQUIST_FRACTION * sr)
    return np.arange(1, int(top // F0) + 1)


def amplitudes(h: np.ndarray, tilt: float) -> np.ndarray:
    return h.astype(np.float64) ** (tilt / (20 * np.log10(2.0)))


def _band(f, a, lo, hi):
    m = (f >= lo) & (f < hi)
    return f[m], a[m]


def tilt_truth(sr: int, tilt: float) -> Dict:
    h = harmonics(sr)
    f, a = h * F0, amplitudes(h, tilt)
    db = 20 * np.log10(a)
    lo_f, lo_a = _band(f, a, 50.0, 1000.0)
    hi_f, hi_a = _band(f, a, 1000.0, 5000.0)
    _, low2 = _band(f, a, 0.0, 2000.0)
    _, high2 = _band(f, a, 2000.0, 5000.0)

    def slope(lo, hi):
        m = (f >= lo) & (f < hi)
        return float(np.polyfit(f[m], db[m], 1)[0])

    return {
        "f0_hz": F0, "tilt_db_per_octave": tilt, "n_harmonics": int(len(h)), "top_harmonic_hz": float(f[-1]),
        "band_limited": bool(f[-1] < 4900.0),
        "alpha_ratio_db": float(10 * np.log10(np.sum(lo_a ** 2) / np.sum(hi_a ** 2))),
        "hammarberg_db": float(20 * np.log10(low2.max() / high2.max())) if len(high2) else None,
        "slope_0_500_db_per_hz": slope(0.0, 500.0),
        "slope_500_1500_db_per_hz": slope(500.0, 1500.0),
        "definitions": "from component amplitudes; alpha ratio is low over high (Eyben et al. 2016 bands)",
    }


def tilt_signal(sr: int, tilt: float) -> Tuple[np.ndarray, Dict]:
    h = harmonics(sr)
    a = amplitudes(h, tilt)
    phase = np.pi * h * (h - 1) / len(h)  # Schroeder phases
    t = np.arange(int(DURATION_S * sr)) / sr
    x = np.zeros(len(t))
    for hk, ak, pk in zip(h, a, phase):
        x += ak * np.cos(2 * np.pi * hk * F0 * t + pk)
    x = x / np.max(np.abs(x)) * PEAK
    return x.astype(np.float32), tilt_truth(sr, tilt)
