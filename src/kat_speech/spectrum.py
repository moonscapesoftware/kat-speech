"""Spectral signals: band-limited noise with a 100 Hz carrier, two-band power shares, alias band, short tones and white noise.

Cleanup step: every function below is copied character for character from the frozen legacy
generators (only two private truth helpers are renamed to public names). Signals are proved
identical to calset_2026-09-26_v1 at all five rates by tests/test_legacy_moves.py. Truth fixes
and tolerance derivations are separate, later changes (spec Part 2).
"""

from __future__ import annotations

from typing import Dict, List, Tuple  # noqa: F401  (used in copied annotations)

import numpy as np

# moved verbatim from kat_speech._legacy.generators L127 (function body unchanged)
def synth_bandlimited_noise(
    cutoff_hz: float,
    duration: float,
    sr: int,
    kind: str = "white",
    seed: int = 42,
    f0_carrier: float = 100.0,
    carrier_frac: float = 0.25,
) -> np.ndarray:
    """Verbatim maths. See calibration_suite.py docstring for the six-attempt design history
    (why a sine carrier, why carrier_frac=0.25, why centroid is biased low by construction)."""
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    t_axis = np.arange(n) / sr
    white = rng.normal(0, 1, n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1 / sr)
    if kind == "pink":
        with np.errstate(divide="ignore"):
            scale = np.where(freqs > 0, 1.0 / np.sqrt(freqs), 0.0)
        spec = spec * scale
    spec[freqs > cutoff_hz] = 0.0
    noise = np.fft.irfft(spec, n)
    noise = noise / (np.max(np.abs(noise)) + 1e-8)
    sine_carrier = np.sin(2 * np.pi * f0_carrier * t_axis)
    sig = carrier_frac * sine_carrier + (1 - carrier_frac) * noise
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.7
    return sig.astype(np.float32)


# moved verbatim from kat_speech._legacy.generators L183 (function body unchanged)
def make_bandlimited_noise(
    cutoff_hz: float, duration: float, sr: int, kind: str = "white", seed: int = 42
) -> Tuple[np.ndarray, Dict]:
    sig = synth_bandlimited_noise(cutoff_hz, duration, sr, kind=kind, seed=seed)
    nyq = sr / 2.0
    truth = {
        "kind": kind,
        "cutoff_hz_nominal": cutoff_hz,
        "cutoff_hz_effective": min(cutoff_hz, nyq),
        "nyquist_limited": cutoff_hz >= nyq,  # expected-null / saturated row at low rates
        "carrier_hz": 100.0,
        "carrier_frac": 0.25,
    }
    return sig, truth


# moved verbatim from kat_speech._legacy.generators L369 (function body unchanged)
def synth_two_band(low_frac, sr, duration=2.0, seed=2, hi_cap=3600):
    rng = np.random.default_rng(seed)
    n = int(duration * sr)

    def band_noise(lo, hi):
        white = rng.normal(0, 1, n)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, 1 / sr)
        spec[(freqs < lo) | (freqs > hi)] = 0.0
        sig = np.fft.irfft(spec, n)
        return sig / (np.sqrt(np.mean(sig**2)) + 1e-8)

    low = band_noise(300, 2900)
    high = band_noise(3100, hi_cap)
    a_low = np.sqrt(low_frac)
    a_high = np.sqrt(1 - low_frac)
    sig = a_low * low + a_high * high
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.7
    return sig.astype(np.float32)


# moved verbatim from kat_speech._legacy.generators L391 (function body unchanged)
def synth_two_band_alias(alias_frac, sr, duration=1.0, seed=42):
    rng = np.random.default_rng(seed)
    n = int(duration * sr)

    def band_noise(lo, hi):
        white = rng.normal(0, 1, n)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, 1 / sr)
        spec[(freqs < lo) | (freqs > hi)] = 0.0
        sig = np.fft.irfft(spec, n)
        return sig / (np.sqrt(np.mean(sig**2)) + 1e-8)

    speech = band_noise(300, 4000)
    alias = band_noise(12000, 16000)
    a_speech = np.sqrt(1 - alias_frac)
    a_alias = np.sqrt(alias_frac)
    sig = a_speech * speech + a_alias * alias
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.7
    return sig.astype(np.float32)


# moved verbatim from kat_speech._legacy.generators L753 (function body unchanged)
def tone_32ms(freq_hz: float, sr: int) -> np.ndarray:  # Test 7, L614
    return np.sin(2 * np.pi * freq_hz * np.arange(int(sr * 0.032)) / sr).astype(np.float32)


# moved verbatim from kat_speech._legacy.generators L757 (function body unchanged)
def white_32ms(sr: int, seed: int = 99) -> np.ndarray:  # Test 7, L622-623
    return np.random.default_rng(seed).normal(0, 1, int(sr * 0.032)).astype(np.float32)


# moved verbatim from kat_speech._legacy.generators L765 (function body unchanged)
def white_1s(sr: int, seed: int = 77) -> np.ndarray:  # Test 8, L643-644
    return np.random.default_rng(seed).normal(0, 1, sr).astype(np.float32)


# ------------------------------------------------------------------- truth (new, not legacy code)
def power_centroid_hz(sig: np.ndarray, sr: int) -> float:
    """Power-weighted mean frequency of the whole signal (one periodogram over the full length).

    The exact spectral centroid of what was written; frame-based estimators scatter around it.
    """
    x = np.asarray(sig, dtype=np.float64)
    p = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return float((f * p).sum() / p.sum())


def alias_share_realised(alias_frac: float, sr: int, alias_lo_hz: float = 12000.0) -> float:
    """Share of power in the 12-16 kHz alias band as actually written.

    Each band is scaled to unit RMS over the bins that exist, so the share is alias_frac
    whenever any of the band lies below Nyquist, and 0 when none does (below 24 kHz here, i.e.
    at 8, 16 and 22.05 kHz the band is empty).
    """
    return float(alias_frac) if sr / 2 > alias_lo_hz else 0.0
