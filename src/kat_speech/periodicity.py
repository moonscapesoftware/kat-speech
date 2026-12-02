"""Periodicity signals: a clean vowel for CPPS, the same vowel at three additive-noise levels, pure noise.

Cleanup step: every function below is copied character for character from the frozen legacy
generators (only two private truth helpers are renamed to public names). Signals are proved
identical to calset_2026-09-26_v1 at all five rates by tests/test_legacy_moves.py. Truth fixes
and tolerance derivations are separate, later changes (spec Part 2).
"""

from __future__ import annotations

from typing import Dict, List, Tuple  # noqa: F401  (used in copied annotations)

import numpy as np

# moved verbatim from kat_speech._legacy.generators L721 (function body unchanged)
def synth_clean_vowel_cpps(f0, duration, sr, formants=None, seed=42):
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


# moved verbatim from kat_speech._legacy.generators L798 (function body unchanged)
def cpps_noisy_series(
    clean: np.ndarray, levels=(0.05, 0.15, 0.3), seed: int = 2
) -> List[np.ndarray]:
    """Test 27, L1702-1706. ONE rng shared across levels, drawn in order - generating a single level
    on its own would NOT reproduce the suite's signal. Always build the whole series."""
    rng = np.random.default_rng(seed)
    out = []
    for lvl in levels:
        s = clean + rng.normal(0, lvl, len(clean))
        out.append((s / (np.max(np.abs(s)) + 1e-8) * 0.7).astype(np.float32))
    return out


# moved verbatim from kat_speech._legacy.generators L811 (function body unchanged)
def cpps_pure_noise(sr: int, seed: int = 3) -> np.ndarray:  # Test 27, L1712-1713
    return (np.random.default_rng(seed).normal(0, 1, int(2.0 * sr)) * 0.5).astype(np.float32)


# ------------------------------------------------------------------- truth (new, not legacy code)
def noise_series_snr_db(clean: np.ndarray, levels=(0.05, 0.15, 0.3), seed: int = 2) -> List[float]:
    """Realised SNR of each cpps_noisy_series level: clean power over added-noise power.

    Rebuilds the same noise draws (one generator shared across levels, in order). The final
    peak normalisation scales signal and noise together, so it does not change the ratio.
    """
    rng = np.random.default_rng(seed)
    c = np.asarray(clean, dtype=np.float64)
    p_clean = float(np.mean(c**2))
    out = []
    for lvl in levels:
        noise = rng.normal(0, lvl, len(clean))
        out.append(10 * np.log10(p_clean / float(np.mean(noise**2))))
    return out
