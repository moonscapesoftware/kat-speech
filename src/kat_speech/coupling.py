"""Phase and coupling signals: quadratic phase coupling, resonance sharpness for group delay, shared-envelope (GNE) coupling.

Cleanup step: every function below is copied character for character from the frozen legacy
generators (only two private truth helpers are renamed to public names). Signals are proved
identical to calset_2026-09-26_v1 at all five rates by tests/test_legacy_moves.py. Truth fixes
and tolerance derivations are separate, later changes (spec Part 2).
"""

from __future__ import annotations

from typing import Dict, List, Tuple  # noqa: F401  (used in copied annotations)

import numpy as np

# moved verbatim from kat_speech._legacy.generators L315 (function body unchanged)
def synth_qpc_signal(f_a, f_b, sr, duration, coupled, seed):
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    win_size = 512
    hop = win_size // 2
    n_frames = (n - win_size) // hop + 1
    sig = np.zeros(n)
    t_local = np.arange(win_size) / sr
    for frame_idx in range(n_frames):
        start = frame_idx * hop
        phi_a = rng.uniform(0, 2 * np.pi)
        phi_b = rng.uniform(0, 2 * np.pi)
        phi_c = (phi_a + phi_b) if coupled else rng.uniform(0, 2 * np.pi)
        frame_sig = (
            np.cos(2 * np.pi * f_a * t_local + phi_a)
            + np.cos(2 * np.pi * f_b * t_local + phi_b)
            + np.cos(2 * np.pi * (f_a + f_b) * t_local + phi_c)
        )
        end = min(start + win_size, n)
        sig[start:end] += frame_sig[: end - start]
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.7
    return sig.astype(np.float32)


# moved verbatim from kat_speech._legacy.generators L340 (function body unchanged)
def formant_resonator_modgd(sig, f_hz, bw_hz, sr):
    theta = 2 * np.pi * f_hz / sr
    r = np.exp(-np.pi * bw_hz / sr)
    a1 = -2 * r * np.cos(theta)
    a2 = r**2
    gain = (1 - r**2) * np.sin(theta) if np.sin(theta) != 0 else (1 - r)
    from scipy.signal import lfilter

    return lfilter([gain], [1, a1, a2], sig)


# moved verbatim from kat_speech._legacy.generators L352 (function body unchanged)
def synth_glottal_for_modgd(f0, duration, sr, seed=42):
    t = 0.0
    pulse_times = []
    while t < duration:
        pulse_times.append(t)
        t += 1.0 / f0
    n = int(duration * sr)
    sig = np.zeros(n)
    for pt in pulse_times:
        idx = int(pt * sr)
        if idx < n:
            sig[idx] = 1.0
    pulse_shape = np.exp(-np.arange(int(sr * 0.003)) / (sr * 0.0008))
    return np.convolve(sig, pulse_shape, mode="same")


# moved verbatim from kat_speech._legacy.generators L781 (function body unchanged)
def glottal_modgd_set(sr: int) -> Dict[str, np.ndarray]:  # Test 11, L794-801
    bare = synth_glottal_for_modgd(120.0, 1.0, sr).astype(np.float32)
    return {
        "bare": bare,
        "sharp": formant_resonator_modgd(bare.copy(), 1000.0, 30.0, sr),
        "broad": formant_resonator_modgd(bare.copy(), 1000.0, 300.0, sr),
    }


# moved verbatim from kat_speech._legacy.generators L431 (function body unchanged)
def synth_gne_coupled(duration, sr, mod_freq=5.0, seed=42):
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    t = np.arange(n) / sr
    shared_env = 0.5 + 0.5 * np.sin(2 * np.pi * mod_freq * t)
    low_noise = rng.normal(0, 1, n)
    high_noise = rng.normal(0, 1, n)
    from scipy.signal import butter, filtfilt

    b_low, a_low = butter(4, [100 / (sr / 2), 1000 / (sr / 2)], btype="band")
    b_high, a_high = butter(4, [1000 / (sr / 2), 4000 / (sr / 2)], btype="band")
    low_band = filtfilt(b_low, a_low, low_noise) * shared_env
    high_band = filtfilt(b_high, a_high, high_noise) * shared_env
    sig = low_band + high_band
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.7
    return sig.astype(np.float32)


# moved verbatim from kat_speech._legacy.generators L450 (function body unchanged)
def synth_gne_uncoupled(duration, sr, seed=42):
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    low_noise = rng.normal(0, 1, n)
    high_noise = rng.normal(0, 1, n)
    from scipy.signal import butter, filtfilt

    b_low, a_low = butter(4, [100 / (sr / 2), 1000 / (sr / 2)], btype="band")
    b_high, a_high = butter(4, [1000 / (sr / 2), 4000 / (sr / 2)], btype="band")
    low_band = filtfilt(b_low, a_low, low_noise)
    high_band = filtfilt(b_high, a_high, high_noise)
    sig = low_band + high_band
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.7
    return sig.astype(np.float32)
