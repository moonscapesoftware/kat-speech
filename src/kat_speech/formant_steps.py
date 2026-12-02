"""Formant-movement signals built with resonators: a static vowel and a vowel whose F1 steps.

Cleanup step: every function below is copied character for character from the frozen legacy
generators (only two private truth helpers are renamed to public names). Signals are proved
identical to calset_2026-09-26_v1 at all five rates by tests/test_legacy_moves.py. Truth fixes
and tolerance derivations are separate, later changes (spec Part 2).
"""

from __future__ import annotations

from typing import Dict, List, Tuple  # noqa: F401  (used in copied annotations)

import numpy as np

# moved verbatim from kat_speech._legacy.generators L632 (function body unchanged)
def synth_vowel_velocity(f0, duration, sr, formants=None, seed=42):
    n = int(duration * sr)
    t = 0.0
    pulse_times = []
    while t < duration:
        pulse_times.append(t)
        t += 1.0 / f0
    sig = np.zeros(n)
    for pt in pulse_times:
        idx = int(pt * sr)
        if idx < n:
            sig[idx] = 1.0
    pulse_shape = np.exp(-np.arange(int(sr * 0.003)) / (sr * 0.0008))
    sig = np.convolve(sig, pulse_shape, mode="same")
    if formants:
        from scipy.signal import lfilter

        for f_hz, bw in formants:
            theta = 2 * np.pi * f_hz / sr
            r = np.exp(-np.pi * bw / sr)
            a1 = -2 * r * np.cos(theta)
            a2 = r**2
            gain = (1 - r**2) * np.sin(theta) if np.sin(theta) != 0 else (1 - r)
            sig = lfilter([gain], [1, a1, a2], sig)
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.7
    return sig.astype(np.float32)


# moved verbatim from kat_speech._legacy.generators L790 (function body unchanged)
def stepped_f1_velocity(sr: int) -> np.ndarray:  # Test 23, L1476-1479
    segs = [
        synth_vowel_velocity(120.0, 0.3, sr, formants=[(f1, 80), (1500, 100), (2500, 120)])
        for f1 in [400, 800, 400, 800]
    ]
    return np.concatenate(segs).astype(np.float32)
