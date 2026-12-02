"""Timing signals: speech/pause patterns, intensity-pulse rhythm (nPVI), breath noise in pauses.

Cleanup step: every function below is copied character for character from the frozen legacy
generators (only two private truth helpers are renamed to public names). Signals are proved
identical to calset_2026-09-26_v1 at all five rates by tests/test_legacy_moves.py. Truth fixes
and tolerance derivations are separate, later changes (spec Part 2).
"""

from __future__ import annotations

from typing import Dict, List, Tuple  # noqa: F401  (used in copied annotations)

import numpy as np

# moved verbatim from kat_speech._legacy.generators L829 (function body unchanged)
def pause_truth(speech, pauses):
    total = sum(speech) + sum(pauses)
    ms = np.array(pauses) * 1000.0
    return {
        "speech_s": speech,
        "pause_s": pauses,
        "expected_pause_rate": len(pauses) / total,
        "expected_pause_mean_ms": float(ms.mean()),
        "expected_pause_cv": float(ms.std() / ms.mean()) if ms.mean() else None,
    }


# moved verbatim from kat_speech._legacy.generators L825 (function body unchanged)
def nviv_truth(d):
    return {"durations_s": d, "expected_nviv": compute_expected_nviv(d)}


# moved verbatim from kat_speech._legacy.generators L485 (function body unchanged)
def compute_expected_nviv(durations):
    n = len(durations)
    if n < 2:
        return None
    pvi_sum = 0.0
    for k in range(n - 1):
        d_k, d_k1 = durations[k], durations[k + 1]
        avg = (d_k + d_k1) / 2.0
        if avg > 0:
            pvi_sum += abs(d_k - d_k1) / avg
    return 100.0 * pvi_sum / (n - 1)


# moved verbatim from kat_speech._legacy.generators L467 (function body unchanged)
def synth_intensity_pulses(durations, sr, base_freq=150.0, seed=42):
    n_total = int(sum(durations) * sr) + int(0.3 * sr)
    sig = np.zeros(n_total)
    burst_dur = 0.08
    t_burst = np.arange(int(burst_dur * sr)) / sr
    envelope = np.hanning(len(t_burst))
    tone = np.sin(2 * np.pi * base_freq * t_burst) * envelope
    pos = 0.05
    for d in durations:
        idx = int(pos * sr)
        end = min(idx + len(tone), n_total)
        sig[idx:end] += tone[: end - idx]
        pos += d
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.7
    return sig.astype(np.float32)


# moved verbatim from kat_speech._legacy.generators L539 (function body unchanged)
def synth_pause_pattern(speech_durs, pause_durs, sr, f0=120.0, seed=42):
    def make_vowel(dur, sr):
        n = int(dur * sr)
        t = 0.0
        pulse_times = []
        while t < dur:
            pulse_times.append(t)
            t += 1.0 / f0
        sig = np.zeros(n)
        for pt in pulse_times:
            idx = int(pt * sr)
            if idx < n:
                sig[idx] = 1.0
        pulse_shape = np.exp(-np.arange(int(sr * 0.003)) / (sr * 0.0008))
        return np.convolve(sig, pulse_shape, mode="same")[:n]

    segments = []
    for i, sd in enumerate(speech_durs):
        segments.append(make_vowel(sd, sr))
        if i < len(pause_durs):
            segments.append(np.zeros(int(pause_durs[i] * sr)))
    sig = np.concatenate(segments)
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.7
    return sig.astype(np.float32)


# moved verbatim from kat_speech._legacy.generators L566 (function body unchanged)
def make_vowel_ihr(dur, sr, f0=120.0):
    n = int(dur * sr)
    t = 0.0
    pulse_times = []
    while t < dur:
        pulse_times.append(t)
        t += 1.0 / f0
    sig = np.zeros(n)
    for pt in pulse_times:
        idx = int(pt * sr)
        if idx < n:
            sig[idx] = 1.0
    pulse_shape = np.exp(-np.arange(int(sr * 0.003)) / (sr * 0.0008))
    return np.convolve(sig, pulse_shape, mode="same")[:n]


# moved verbatim from kat_speech._legacy.generators L583 (function body unchanged)
def make_pause_hf_ihr(dur, sr, amplitude, seed=1):
    rng = np.random.default_rng(seed)
    n = int(dur * sr)
    if amplitude == 0:
        return np.zeros(n)
    white = rng.normal(0, 1, n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1 / sr)
    spec[(freqs < 4000) | (freqs > 8000)] = 0.0
    noise = np.fft.irfft(spec, n)
    noise = noise / (np.max(np.abs(noise)) + 1e-8) * amplitude
    return noise


# moved verbatim from kat_speech._legacy.generators L598 (function body unchanged)
def synth_breath_pattern_ihr(speech_durs, pause_durs, sr, breath_amplitude=0.0, seed=42):
    segments = []
    for i, sd in enumerate(speech_durs):
        segments.append(make_vowel_ihr(sd, sr))
        if i < len(pause_durs):
            segments.append(make_pause_hf_ihr(pause_durs[i], sr, breath_amplitude, seed=seed + i))
    sig = np.concatenate(segments)
    speech_peak = max(np.max(np.abs(s)) for s in segments[::2])
    sig = sig / (speech_peak + 1e-8) * 0.7
    return sig.astype(np.float32)
