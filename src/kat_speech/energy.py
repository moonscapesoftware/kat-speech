"""Energy signals: Teager-energy tone and band noise, noise-floor consistency pattern.

Cleanup step: every function below is copied character for character from the frozen legacy
generators (only two private truth helpers are renamed to public names). Signals are proved
identical to calset_2026-09-26_v1 at all five rates by tests/test_legacy_moves.py. Truth fixes
and tolerance derivations are separate, later changes (spec Part 2).
"""

from __future__ import annotations

from typing import Dict, List, Tuple  # noqa: F401  (used in copied annotations)

import numpy as np

# moved verbatim from kat_speech._legacy.generators L611 (function body unchanged)
def synth_smooth_tone_teo(freq, duration, sr):
    n = int(duration * sr)
    t = np.arange(n) / sr
    sig = np.sin(2 * np.pi * freq * t)
    return (sig * 0.7).astype(np.float32)


# moved verbatim from kat_speech._legacy.generators L619 (function body unchanged)
def synth_turbulent_noise_teo(band_lo, band_hi, duration, sr, seed=42):
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    white = rng.normal(0, 1, n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1 / sr)
    spec[(freqs < band_lo) | (freqs > band_hi)] = 0.0
    sig = np.fft.irfft(spec, n)
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.7
    return sig.astype(np.float32)


# moved verbatim from kat_speech._legacy.generators L684 (function body unchanged)
def synth_silent_frame_pattern(duration, sr, consistent_floor, floor_amplitude=0.001, seed=42):
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    frame_len = int(sr * 20 / 1000)
    n_frames = n // frame_len
    if consistent_floor:
        base_frame = rng.normal(0, floor_amplitude, frame_len)
        sig = np.tile(base_frame, n_frames)
    else:
        sig = rng.normal(0, floor_amplitude, n_frames * frame_len)
    return sig[:n].astype(np.float32)
