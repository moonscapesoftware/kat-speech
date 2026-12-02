"""Derived tolerances (spec Part 2, section 4): written before any tool is scored.

Each function states what drives the error and returns a bound. Where the bound depends only
on the signal it is a number; where it depends on the tool's analysis settings (hop, window,
FFT size) the caller supplies them, and the release publishes the formula. Basis for every
value here: "derivation" in the release tolerance register (release_tolerances_v1.toml).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

BOERSMA_REL = 5.0e-4  # Boersma (1993) Table 1, register v2 F0_synthetic_periodic


def slope_tolerance(f0_start: float, f0_end: float, duration: float, sr: int,
                    per_frame_rel: float = BOERSMA_REL) -> float:
    """Worst-case error of a least-squares F0 slope (Hz/s) for the pulse glides.

    Per-frame F0 error: Boersma's bound plus the pulse-grid term. Pulses sit at int(t * sr),
    so each period is off by less than one sample, giving an F0 error below F0^2 / sr.
    With every frame wrong by up to eps in the worst direction, the fitted slope is off by at
    most eps * sum|t - tbar| / sum (t - tbar)^2 = 3 eps / D for frames spread evenly over D.
    """
    f0max = max(f0_start, f0_end)
    eps = per_frame_rel * f0max + f0max**2 / sr
    return 3.0 * eps / duration


def voiced_frames_range(duration: float, hop: float, window: float):
    """Range of voiced-frame counts for a steady voice of length D (s), given the tool's frame
    hop and analysis window (s): from frames whose whole window fits inside the voice
    (floor((D - W) / hop) + 1) to frames whose window touches it (ceil(D / hop) + 1)."""
    lo = max(0, math.floor((duration - window) / hop) + 1)
    hi = math.ceil(duration / hop) + 1
    return lo, hi


def window_leakage(window: str, n_fft: int, sr: int, guard_hz: float, pad: int = 64) -> float:
    """Share of a window's power spectrum lying more than guard_hz from its centre.

    The two-band and alias signals leave a guard gap between bands (two-band: 2900-3100 Hz
    around a 3 kHz split, i.e. 100 Hz each side; alias: 4000-12000 Hz). An estimator using
    this window can move at most this share of power across the split, so it bounds the error
    of a measured power share.
    """
    from scipy.signal import get_window

    w = get_window(window, n_fft, fftbins=True)
    spec = np.abs(np.fft.fft(w, n_fft * pad)) ** 2
    f = np.abs(np.fft.fftfreq(n_fft * pad, 1 / sr))
    return float(spec[f > guard_hz].sum() / spec.sum())


def npvi_tolerance(durations: Sequence[float], hop: float) -> float:
    """First-order bound on nPVI error when each interval is off by up to one frame hop.

    nPVI = 100 / (m - 1) * sum 2|a - b| / (a + b) over neighbouring intervals a, b. With each
    of a, b moved by up to h, one term moves by at most 4h / (a + b) * (1 + |a - b| / (a + b)).
    """
    d = np.asarray(durations, dtype=float)
    a, b = d[:-1], d[1:]
    terms = 4 * hop / (a + b) * (1 + np.abs(a - b) / (a + b))
    return float(100.0 / (len(d) - 1) * terms.sum())
