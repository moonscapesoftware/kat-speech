"""
tools/calibration/generators.py
===============================
Known-answer SIGNAL GENERATORS for the MARE calibration suite - importable, side-effect free.

Why this file exists (2026-09-26): calibration_suite.py runs its whole test suite at module
scope and deliberately refuses to be imported, so its generators could not be reused (the
KlattGrid check, the jitter ground-truth work and the cross-tool bench all had to copy code).
This module holds the generators on their own; calibration_suite.py stays the test RUNNER.

Contract
--------
* Every generator is a pure function of its arguments (fixed seeds, no file I/O, no globals).
* `sr` is ALWAYS an explicit argument - there is no module-level default rate.
* The maths is copied VERBATIM from calibration_suite.py (line refs below). verify_generators.py
  proves the 16 kHz output is sample-identical to the committed test_assets before anything
  else is changed. Do not "clean up" the maths without re-running that check.
* Ground truth is what was CONSTRUCTED, not the nominal parameter (MARE_VALIDATION_SUITE_
  DICTIONARY.txt 4.1): e.g. make_vowel() reports the jitter realised by the integer-sample pulse
  grid, not the requested jitter_pct.

Dependencies: numpy, scipy (lfilter). librosa only for expected_alpha_ratio(); parselmouth only
for the KlattGrid generator (added later). Nothing from MARE itself - the generator must not
depend on the instrument it calibrates.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Formants = Sequence[Tuple[float, float]]  # [(centre_hz, bandwidth_hz), ...]


# --------------------------------------------------------------------------------------------
# Vowel / glottal pulse train   (calibration_suite.py L112-143)
# --------------------------------------------------------------------------------------------
def pulse_times(f0: float, duration: float, jitter_pct: float, seed: int) -> List[float]:
    """Continuous-time glottal pulse instants, consuming the RNG exactly as the original loop."""
    rng = np.random.default_rng(seed)
    t, times = 0.0, []
    while t < duration:
        times.append(t)
        period = 1.0 / f0
        if jitter_pct > 0:
            period = period + rng.normal(0, jitter_pct) * period
        t += period
    return times


def pulse_indices(f0: float, duration: float, sr: int, jitter_pct: float, seed: int) -> np.ndarray:
    """Sample positions actually written into the signal: int(pt * sr), kept only if in range."""
    n = int(duration * sr)
    idx = [int(pt * sr) for pt in pulse_times(f0, duration, jitter_pct, seed)]
    return np.array([i for i in idx if i < n], dtype=np.int64)


def resonant_filter(sig: np.ndarray, f_hz: float, bw_hz: float, sr: int) -> np.ndarray:
    """2-pole resonator. NOTE: cascading these is the known-defective formant method (F2/F3
    phantom poles, MARE_DATA_DICTIONARY f2_mean). Kept for bit-exact legacy reproduction only;
    use the KlattGrid generator for formant ground truth."""
    from scipy import signal as sp_signal

    r = np.exp(-np.pi * bw_hz / sr)
    theta = 2 * np.pi * f_hz / sr
    return sp_signal.lfilter([1 - r], [1, -2 * r * np.cos(theta), r**2], sig)


def synth_vowel_with_jitter(
    f0: float,
    duration: float,
    sr: int,
    jitter_pct: float = 0.0,
    formants: Optional[Formants] = None,
    seed: int = 42,
) -> np.ndarray:
    """Verbatim signal maths of calibration_suite.synth_vowel_with_jitter (sr now required)."""
    n_samples = int(duration * sr)
    sig = np.zeros(n_samples)
    for idx in pulse_indices(f0, duration, sr, jitter_pct, seed):
        sig[idx] = 1.0
    pulse_shape = np.exp(-np.arange(int(sr * 0.003)) / (sr * 0.0008))
    sig = np.convolve(sig, pulse_shape, mode="same")
    if formants:
        for f_hz, bw in formants:
            sig = resonant_filter(sig, f_hz, bw, sr)
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.7
    return sig.astype(np.float32)


def vowel_truth(f0: float, duration: float, sr: int, jitter_pct: float, seed: int) -> Dict:
    """Constructed ground truth from the realised pulse grid (not the nominal parameters)."""
    idx = pulse_indices(f0, duration, sr, jitter_pct, seed)
    periods = np.diff(idx).astype(float)
    return {
        "f0_nominal_hz": f0,
        "jitter_pct_nominal": jitter_pct,
        "n_pulses": int(len(idx)),
        "f0_realised_hz": float(sr / periods.mean()),
        "jitter_local_realised": float(np.mean(np.abs(np.diff(periods))) / periods.mean()),
        "period_cv_realised": float(periods.std() / periods.mean()),
        "pulse_indices_sha256": _sha(idx),
    }


def make_vowel(
    f0: float,
    duration: float,
    sr: int,
    jitter_pct: float = 0.0,
    formants: Optional[Formants] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict]:
    sig = synth_vowel_with_jitter(f0, duration, sr, jitter_pct, formants, seed)
    truth = vowel_truth(f0, duration, sr, jitter_pct, seed)
    truth["formants_nominal"] = [list(f) for f in formants] if formants else None
    truth["formant_method"] = (
        "cascaded_biquad (legacy; not valid F2/F3 ground truth)" if formants else None
    )
    return sig, truth


# --------------------------------------------------------------------------------------------
# Band-limited noise + sine carrier   (calibration_suite.py L146-232)
# --------------------------------------------------------------------------------------------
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


def expected_alpha_ratio(sig: np.ndarray, sr: int) -> float:
    """Independent recomputation of MARE's 'spectral_tilt' (= alpha ratio, dB)
    (calibration_suite.py L86-109, verbatim)."""
    import librosa as _librosa

    S = np.abs(_librosa.stft(sig, n_fft=2048, hop_length=512)) ** 2
    freqs = _librosa.fft_frequencies(sr=sr, n_fft=2048)
    low, high = freqs < 1000, freqs >= 1000
    low_e = np.mean(S[low, :]) if np.any(low) else 1e-10
    high_e = np.mean(S[high, :]) if np.any(high) else 1e-10
    return float(10 * np.log10(low_e / max(high_e, 1e-10)))


def expected_lowhigh_1k_v2(sig: np.ndarray, sr: int) -> float:
    """Independent recomputation of MARE's lowhigh_1k_power_ratio_db v2 (VD 4.74): mean per-bin STFT
    power 50-1000 Hz over 1000-5000 Hz, dB. expected_alpha_ratio above is the v1 definition (history).
    """
    import librosa as _librosa

    S = np.abs(_librosa.stft(sig, n_fft=2048, hop_length=512)) ** 2
    freqs = _librosa.fft_frequencies(sr=sr, n_fft=2048)
    low = (freqs >= 50.0) & (freqs < 1000.0)
    high = (freqs >= 1000.0) & (freqs < 5000.0)
    return float(10 * np.log10(np.mean(S[low, :]) / np.mean(S[high, :])))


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


# --------------------------------------------------------------------------------------------
# Speech / silence pattern   (calibration_suite.py L235-281)
# --------------------------------------------------------------------------------------------
def make_speech_silence_pattern(
    speech_ratio_target: float, duration: float, sr: int, f0: float = 120.0, seed: int = 42
) -> Tuple[np.ndarray, Dict]:
    """Verbatim maths. Returns the realised ratio, which is what the legacy _ratio.txt stored."""
    n = int(duration * sr)
    sig = np.zeros(n)
    speech_samples_total = int(duration * speech_ratio_target * sr)
    n_chunks = 5
    chunk_speech = speech_samples_total // n_chunks
    chunk_total = n // n_chunks
    vowel = synth_vowel_with_jitter(f0=f0, duration=chunk_speech / sr, sr=sr, seed=seed)
    # RATE FIX (2026-09-26): int((chunk_speech/sr)*sr) can round to chunk_speech-1 at rates other than
    # 16 kHz, leaving the vowel one sample short and crashing the placement below. Pad (only when
    # short) to exactly chunk_speech. At 16 kHz the lengths already match, so output is unchanged
    # (verify_generators.py Part A still requires bit-exact legacy assets).
    if len(vowel) < chunk_speech:
        vowel = np.pad(vowel, (0, chunk_speech - len(vowel)))
    vowel = vowel[:chunk_speech]
    fade_len = min(int(sr * 0.005), len(vowel) // 4) if len(vowel) > 8 else 0
    if fade_len > 0:
        fade_in = 0.5 * (1 - np.cos(np.pi * np.arange(fade_len) / fade_len))
        vowel[:fade_len] *= fade_in
        vowel[-fade_len:] *= fade_in[::-1]
    pos = 0
    for _ in range(n_chunks):
        end_speech = min(pos + chunk_speech, n)
        sig[pos:end_speech] = vowel[: end_speech - pos]
        pos = min(pos + chunk_total, n)
    actual_ratio = speech_samples_total / n
    truth = {
        "speech_ratio_nominal": speech_ratio_target,
        "speech_ratio_realised": actual_ratio,
        "note": "speech_ratio is Brouhaha (neural VAD); synthetic signals cannot validate it",
    }
    return sig.astype(np.float32), truth


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def _sha(arr: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


# Legacy 16 kHz asset specs - exactly the calls calibration_suite.py makes (L411-467, 507-510,
# 535-545, 828-859). Stem -> (factory, kwargs). Used by verify_generators.py.
LEGACY_VOWEL_FORMANTS = [(700, 80), (1220, 90), (2600, 120)]
LEGACY_SPECS: Dict[str, Tuple[str, Dict]] = {
    **{
        f"vowel_f0-{f0}_clean_formants-700-1220-2600": (
            "vowel",
            dict(f0=float(f0), duration=1.0, jitter_pct=0.0, formants=LEGACY_VOWEL_FORMANTS),
        )
        for f0 in (100, 120, 150, 220)
    },
    **{
        f"vowel_f0-120_jitter-{str(j).replace('.', 'p')}_formants-700-1220-2600": (
            "vowel",
            dict(f0=120.0, duration=1.0, jitter_pct=j, formants=LEGACY_VOWEL_FORMANTS),
        )
        for j in (0.005, 0.02, 0.05)
    },
    "vowel_f0-120_schwa-like_formants-500-1500-2500": (
        "vowel",
        dict(f0=120.0, duration=1.0, formants=[(500, 80), (1500, 100), (2500, 120)]),
    ),
    "vowel_f0-120_open-like_formants-700-1220-2600": (
        "vowel",
        dict(f0=120.0, duration=1.0, formants=[(700, 90), (1220, 100), (2600, 130)]),
    ),
    "vowel_f0-120_close-like_formants-300-2200-2900": (
        "vowel",
        dict(f0=120.0, duration=1.0, formants=[(300, 60), (2200, 110), (2900, 120)]),
    ),
    **{
        f"noise_{k}_cutoff-{c}": ("noise", dict(cutoff_hz=float(c), duration=1.0, kind=k))
        for c, k in ((4000, "white"), (6000, "white"), (4000, "pink"))
    },
    **{
        f"speechpattern_ratio-{str(r).replace('.', 'p')}": (
            "speech",
            dict(speech_ratio_target=r, duration=5.0),
        )
        for r in (0.3, 0.5, 0.7)
    },
}

FACTORIES = {
    "vowel": make_vowel,
    "noise": make_bandlimited_noise,
    "speech": make_speech_silence_pattern,
}


def build(stem: str, sr: int) -> Tuple[np.ndarray, Dict]:
    """Generate a legacy-spec asset at any rate: returns (float32 signal, ground-truth dict)."""
    kind, kwargs = LEGACY_SPECS[stem]
    sig, truth = FACTORIES[kind](sr=sr, **kwargs)
    truth.update({"stem": stem, "generator": kind, "sr": sr, "signal_sha256": _sha(sig)})
    return sig, truth


# ============================================================================================
# FEATURE GENERATORS (Tests 10-27) - VERBATIM function source copied by AST line span from
# calibration_suite.py (cross_tool_bench/_extract_generators.py). Each carries its source line
# range and a source SHA-256 prefix. Do not edit these bodies: verify_generators.py re-extracts the
# originals and asserts identical output. All take sr explicitly; none reads a module rate.
# ============================================================================================


# verbatim from calibration_suite.py L702-721  src-sha256[:16]=733b7de6e42489cf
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


# verbatim from calibration_suite.py L769-776  src-sha256[:16]=6f3386a8556b75b6
def formant_resonator_modgd(sig, f_hz, bw_hz, sr):
    theta = 2 * np.pi * f_hz / sr
    r = np.exp(-np.pi * bw_hz / sr)
    a1 = -2 * r * np.cos(theta)
    a2 = r**2
    gain = (1 - r**2) * np.sin(theta) if np.sin(theta) != 0 else (1 - r)
    from scipy.signal import lfilter

    return lfilter([gain], [1, a1, a2], sig)


# verbatim from calibration_suite.py L778-792  src-sha256[:16]=71e25cd86eb9b71f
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


# verbatim from calibration_suite.py L890-906  src-sha256[:16]=ce661182841e0de5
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


# verbatim from calibration_suite.py L947-963  src-sha256[:16]=fd6844a6374f190a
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


# verbatim from calibration_suite.py L993-1004  src-sha256[:16]=dcc7a6a0341dbc9f
def synth_mdct_block_artifact(
    duration, sr, block_size=576, spike_amplitude=1.0, base_amplitude=0.1, seed=42
):
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    sig = rng.normal(0, base_amplitude, n)
    n_blocks = n // block_size
    spike_width = 4
    for i in range(1, n_blocks):
        idx = i * block_size
        seg = sig[max(0, idx - spike_width) : idx + spike_width]
        sig[max(0, idx - spike_width) : idx + spike_width] += rng.normal(
            0, spike_amplitude, len(seg)
        )
    return sig.astype(np.float32)


# verbatim from calibration_suite.py L1037-1051  src-sha256[:16]=97222df533604d80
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


# verbatim from calibration_suite.py L1053-1065  src-sha256[:16]=5e4b02c795e173bc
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


# verbatim from calibration_suite.py L1103-1117  src-sha256[:16]=5f69f7abb5723f93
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


# verbatim from calibration_suite.py L1119-1129  src-sha256[:16]=052e2edabe6c219b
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


# verbatim from calibration_suite.py L1156-1173  src-sha256[:16]=218ff0ee6ee2212e
def synth_f0_declining(f0_start, f0_end, duration, sr, seed=42):
    n = int(duration * sr)
    t_pulse = 0.0
    pulse_times = []
    while t_pulse < duration:
        pulse_times.append(t_pulse)
        frac = t_pulse / duration
        instantaneous_f0 = f0_start + (f0_end - f0_start) * frac
        t_pulse += 1.0 / instantaneous_f0
    sig = np.zeros(n)
    for pt in pulse_times:
        idx = int(pt * sr)
        if idx < n:
            sig[idx] = 1.0
    pulse_shape = np.exp(-np.arange(int(sr * 0.003)) / (sr * 0.0008))
    sig = np.convolve(sig, pulse_shape, mode="same")
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.7
    return sig.astype(np.float32)


# verbatim from calibration_suite.py L1196-1211  src-sha256[:16]=4a5f5c82383b2779
def synth_steady_vowel_vf(f0, duration, sr, seed=42):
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
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.7
    return sig.astype(np.float32)


# verbatim from calibration_suite.py L1242-1264  src-sha256[:16]=692e2125990fbef5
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


# verbatim from calibration_suite.py L1308-1321  src-sha256[:16]=a1cbd9b4a924324e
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


# verbatim from calibration_suite.py L1323-1334  src-sha256[:16]=bc43eaf195bd998c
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


# verbatim from calibration_suite.py L1336-1345  src-sha256[:16]=0bd7a2056a594073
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


# verbatim from calibration_suite.py L1385-1389  src-sha256[:16]=45e9ed50a1043383
def synth_smooth_tone_teo(freq, duration, sr):
    n = int(duration * sr)
    t = np.arange(n) / sr
    sig = np.sin(2 * np.pi * freq * t)
    return (sig * 0.7).astype(np.float32)


# verbatim from calibration_suite.py L1391-1400  src-sha256[:16]=1c07938f48dcc1cb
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


# verbatim from calibration_suite.py L1446-1470  src-sha256[:16]=414ba16fee032ebe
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


# verbatim from calibration_suite.py L1513-1531  src-sha256[:16]=5f04eab8926e9f07
def synth_decay_tail_drr(lf_decay_rate, hf_decay_rate, duration, sr, seed):
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    onset_idx = n // 3
    lf_noise = rng.normal(0, 1, n)
    hf_noise = rng.normal(0, 1, n)
    lf_envelope = np.zeros(n)
    hf_envelope = np.zeros(n)
    decay_len = n - onset_idx
    lf_envelope[onset_idx:] = np.exp(-lf_decay_rate * np.arange(decay_len))
    hf_envelope[onset_idx:] = np.exp(-hf_decay_rate * np.arange(decay_len))
    from scipy.signal import butter, sosfilt

    sos_lf = butter(4, 1000 / (sr / 2), btype="low", output="sos")
    sos_hf = butter(4, 4000 / (sr / 2), btype="high", output="sos")
    lf_band = sosfilt(sos_lf, lf_noise) * lf_envelope
    hf_band = sosfilt(sos_hf, hf_noise) * hf_envelope
    sig = lf_band + hf_band
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.7
    return sig.astype(np.float32), onset_idx / sr


# verbatim from calibration_suite.py L1566-1576  src-sha256[:16]=3f3e134734eec50d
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


# verbatim from calibration_suite.py L1608-1627  src-sha256[:16]=3b1d721c67176d7b
def synth_vowel_with_shimmer(f0, duration, sr, shimmer_pct=0.0, seed=42):
    rng = np.random.default_rng(seed)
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
            amp = 1.0
            if shimmer_pct > 0:
                amp += rng.normal(0, shimmer_pct)
            sig[idx] = amp
    pulse_shape = np.exp(-np.arange(int(sr * 0.003)) / (sr * 0.0008))
    sig = np.convolve(sig, pulse_shape, mode="same")
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.7
    return sig.astype(np.float32)


# verbatim from calibration_suite.py L1663-1687  src-sha256[:16]=a99931e4b36dd4ee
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


# ============================================================================================
# INLINE SIGNALS - signals calibration_suite.py builds inline (no function). Hand-written here;
# verify_generators.py checks each against the original source line, evaluated at 16 kHz.
# ============================================================================================
def tone_32ms(freq_hz: float, sr: int) -> np.ndarray:  # Test 7, L614
    return np.sin(2 * np.pi * freq_hz * np.arange(int(sr * 0.032)) / sr).astype(np.float32)


def white_32ms(sr: int, seed: int = 99) -> np.ndarray:  # Test 7, L622-623
    return np.random.default_rng(seed).normal(0, 1, int(sr * 0.032)).astype(np.float32)


def periodic_100hz_1s(sr: int) -> np.ndarray:  # Test 8, L638
    return np.sin(2 * np.pi * 100.0 * np.arange(sr) / sr).astype(np.float32)


def white_1s(sr: int, seed: int = 77) -> np.ndarray:  # Test 8, L643-644
    return np.random.default_rng(seed).normal(0, 1, sr).astype(np.float32)


def gaussian_sample(seed: int = 55, n: int = 100000) -> np.ndarray:  # Test 9, L668-669 (float64)
    return np.random.default_rng(seed).normal(0, 1, n)


def laplace_sample(seed: int = 66, n: int = 100000) -> np.ndarray:  # Test 9, L678-679 (float64)
    return np.random.default_rng(seed).laplace(0, 1, n)


def mdct_control(sr: int, seed: int = 2) -> np.ndarray:  # Test 15, L1013-1014
    return (np.random.default_rng(seed).normal(0, 0.3, int(2.0 * sr))).astype(np.float32)


def glottal_modgd_set(sr: int) -> Dict[str, np.ndarray]:  # Test 11, L794-801
    bare = synth_glottal_for_modgd(120.0, 1.0, sr).astype(np.float32)
    return {
        "bare": bare,
        "sharp": formant_resonator_modgd(bare.copy(), 1000.0, 30.0, sr),
        "broad": formant_resonator_modgd(bare.copy(), 1000.0, 300.0, sr),
    }


def stepped_f1_velocity(sr: int) -> np.ndarray:  # Test 23, L1476-1479
    segs = [
        synth_vowel_velocity(120.0, 0.3, sr, formants=[(f1, 80), (1500, 100), (2500, 120)])
        for f1 in [400, 800, 400, 800]
    ]
    return np.concatenate(segs).astype(np.float32)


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


def cpps_pure_noise(sr: int, seed: int = 3) -> np.ndarray:  # Test 27, L1712-1713
    return (np.random.default_rng(seed).normal(0, 1, int(2.0 * sr)) * 0.5).astype(np.float32)


# ============================================================================================
# SUITE REGISTRY - every signal Tests 6-27 generate, with the EXACT call-site arguments, and the
# sample rate turned into a parameter. suite_signals(sr) yields (test, label, signal, truth).
#   rate_dependent=False : the maths does not involve sr (Test 9) - generate once, not per rate.
#   legacy_sr            : the original call site used a FIXED rate regardless of MARE_SR
#                          (Test 14 at 44100 / 16000). Used by the 16 kHz equivalence check.
#   min_sr               : below this rate the signal cannot represent its target (Nyquist) -
#                          the row is expected-null / saturated, not a failure.
# Tests 1-6 and 12 use the legacy vowel/noise/speech assets (LEGACY_SPECS / build()).
# ============================================================================================
def _nviv_truth(d):
    return {"durations_s": d, "expected_nviv": compute_expected_nviv(d)}


def _pause_truth(speech, pauses):
    total = sum(speech) + sum(pauses)
    ms = np.array(pauses) * 1000.0
    return {
        "speech_s": speech,
        "pause_s": pauses,
        "expected_pause_rate": len(pauses) / total,
        "expected_pause_mean_ms": float(ms.mean()),
        "expected_pause_cv": float(ms.std() / ms.mean()) if ms.mean() else None,
    }


SUITE: List[Dict] = [
    # Test 7 - IAIF residual entropy
    dict(
        test=7,
        label="tone_1000hz_32ms",
        fn=lambda sr: tone_32ms(1000.0, sr),
        truth={"expected_entropy": 0.0},
    ),
    dict(
        test=7,
        label="tone_2000hz_32ms",
        fn=lambda sr: tone_32ms(2000.0, sr),
        truth={"expected_entropy": 0.0},
        min_sr=4001,
    ),
    dict(
        test=7,
        label="white_32ms",
        fn=lambda sr: white_32ms(sr),
        truth={"expected": "near log2(n_bins)"},
    ),
    # Test 8 - IAIF phase coherence
    dict(
        test=8, label="periodic_100hz_1s", fn=periodic_100hz_1s, truth={"expected_coherence": 1.0}
    ),
    dict(test=8, label="white_1s", fn=white_1s, truth={"expected_coherence": 2 / np.pi}),
    # Test 9 - residual kurtosis / skew (pure statistics, no sample rate)
    dict(
        test=9,
        label="gaussian_100k",
        fn=lambda sr: gaussian_sample(),
        rate_dependent=False,
        truth={"excess_kurtosis": 0.0, "skew": 0.0},
    ),
    dict(
        test=9,
        label="laplace_100k",
        fn=lambda sr: laplace_sample(),
        rate_dependent=False,
        truth={"excess_kurtosis": 3.0},
    ),
    # Test 10 - bicoherence (quadratic phase coupling, f_a=500, f_b=1200, 2 s, seed 1)
    dict(
        test=10,
        label="qpc_coupled",
        fn=lambda sr: synth_qpc_signal(500.0, 1200.0, sr, 2.0, True, 1),
        truth={"f_a": 500.0, "f_b": 1200.0, "coupled": True},
        min_sr=3401,
    ),
    dict(
        test=10,
        label="qpc_uncoupled",
        fn=lambda sr: synth_qpc_signal(500.0, 1200.0, sr, 2.0, False, 1),
        truth={"f_a": 500.0, "f_b": 1200.0, "coupled": False},
        min_sr=3401,
    ),
    # Test 11 - modgd_var (expected ordering sharp > broad > bare)
    *[
        dict(
            test=11,
            label=f"glottal_modgd_{k}",
            fn=(lambda sr, k=k: glottal_modgd_set(sr)[k]),
            truth={"resonance_1000hz_bw": {"bare": None, "sharp": 30.0, "broad": 300.0}[k]},
        )
        for k in ("bare", "sharp", "broad")
    ],
    # Test 13 - iaif_hf_energy_ratio (3 kHz split; hi band capped at 3600 Hz)
    *[
        dict(
            test=13,
            label=f"two_band_hf{hf}",
            fn=(lambda sr, hf=hf: synth_two_band(1 - hf, sr, seed=1)),
            truth={"hf_power_frac": hf},
        )
        for hf in (0.2, 0.5, 0.8)
    ],
    dict(
        test=13,
        label="two_band_sr_sweep_hf0.5",
        fn=lambda sr: synth_two_band(0.5, sr, seed=2),
        truth={"hf_power_frac": 0.5},
    ),
    # Test 14 - spectral_aliasing_ratio (alias band 12-16 kHz; MARE gates sr < 32000 -> NaN)
    *[
        dict(
            test=14,
            label=f"two_band_alias{a}",
            fn=(lambda sr, a=a: synth_two_band_alias(a, sr, seed=1)),
            truth={"alias_power_frac": a},
            legacy_sr=44100,
            min_sr=32000,
        )
        for a in (0.1, 0.3, 0.6)
    ],
    dict(
        test=14,
        label="two_band_alias_gate",
        fn=lambda sr: synth_two_band_alias(0.3, sr, seed=2),
        truth={"expected": "NaN when sr < 32000 (by-design gate)"},
        legacy_sr=16000,
    ),
    # Test 15 - codec_mdct_score (576-sample blocks)
    *[
        dict(
            test=15,
            label=f"mdct_spike{a}",
            fn=(lambda sr, a=a: synth_mdct_block_artifact(2.0, sr, spike_amplitude=a, seed=1)),
            truth={"spike_amplitude": a, "block": 576},
        )
        for a in (0.2, 0.5, 1.0)
    ],
    dict(
        test=15,
        label="mdct_control",
        fn=mdct_control,
        truth={"expected": "~1.0 (no block structure)"},
    ),
    # Test 16 - gne_ratio
    *[
        dict(
            test=16,
            label=f"gne_coupled_{m}hz",
            fn=(lambda sr, m=m: synth_gne_coupled(2.0, sr, mod_freq=m, seed=1)),
            truth={"coupled": True, "mod_hz": m},
        )
        for m in (3.0, 5.0, 8.0)
    ],
    dict(
        test=16,
        label="gne_uncoupled",
        fn=lambda sr: synth_gne_uncoupled(2.0, sr, seed=2),
        truth={"coupled": False},
    ),
    # Test 17 - nviv
    dict(
        test=17,
        label="intensity_regular",
        fn=lambda sr: synth_intensity_pulses([0.3] * 6, sr, seed=1),
        truth=_nviv_truth([0.3] * 6),
    ),
    dict(
        test=17,
        label="intensity_irregular",
        fn=lambda sr: synth_intensity_pulses([0.2, 0.4] * 3, sr, seed=2),
        truth=_nviv_truth([0.2, 0.4] * 3),
    ),
    # Test 18 - f0_declination_slope
    *[
        dict(
            test=18,
            label=f"f0_{int(a)}_to_{int(b)}",
            fn=(lambda sr, a=a, b=b, d=d: synth_f0_declining(a, b, d, sr, seed=1)),
            truth={"slope_hz_per_s": (b - a) / d},
        )
        for a, b, d in ((150.0, 100.0, 1.5), (100.0, 150.0, 1.5), (120.0, 120.0, 1.0))
    ],
    # Test 19 - f0_voiced_frames
    *[
        dict(
            test=19,
            label=f"steady_vowel_{d}s",
            fn=(lambda sr, d=d: synth_steady_vowel_vf(120.0, d, sr, seed=1)),
            truth={"duration_s": d},
        )
        for d in (0.5, 1.0, 2.0, 3.0)
    ],
    # Test 20 - pause features
    dict(
        test=20,
        label="pauses_equal",
        fn=lambda sr: synth_pause_pattern([0.5] * 4, [0.2] * 3, sr, seed=1),
        truth=_pause_truth([0.5] * 4, [0.2] * 3),
    ),
    dict(
        test=20,
        label="pauses_varied",
        fn=lambda sr: synth_pause_pattern([0.5] * 5, [0.1, 0.2, 0.3, 0.4], sr, seed=2),
        truth=_pause_truth([0.5] * 5, [0.1, 0.2, 0.3, 0.4]),
    ),
    # Test 21 - inhalation_energy_ratio
    dict(
        test=21,
        label="breath_0.0",
        fn=lambda sr: synth_breath_pattern_ihr(
            [0.5] * 3, [0.5] * 2, sr, breath_amplitude=0.0, seed=1
        ),
        truth={"breath_amplitude": 0.0},
    ),
    *[
        dict(
            test=21,
            label=f"breath_{a}",
            fn=(
                lambda sr, a=a: synth_breath_pattern_ihr(
                    [0.5] * 3, [0.5] * 2, sr, breath_amplitude=a, seed=2
                )
            ),
            truth={"breath_amplitude": a},
        )
        for a in (0.01, 0.02, 0.03, 0.05)
    ],
    # Test 22 - teo_std_low / high (bands 500-2500 / 3500-7500 Hz)
    dict(
        test=22,
        label="teo_smooth_500hz",
        fn=lambda sr: synth_smooth_tone_teo(500.0, 1.0, sr),
        truth={"expected": "near-floor both bands"},
    ),
    dict(
        test=22,
        label="teo_noise_low_band",
        fn=lambda sr: synth_turbulent_noise_teo(500, 2500, 1.0, sr, seed=1),
        truth={"band_hz": [500, 2500]},
        min_sr=5001,
    ),
    dict(
        test=22,
        label="teo_noise_high_band",
        fn=lambda sr: synth_turbulent_noise_teo(3500, 7500, 1.0, sr, seed=2),
        truth={"band_hz": [3500, 7500]},
        min_sr=15001,
    ),
    # Test 23 - f1/f2 velocity
    dict(
        test=23,
        label="velocity_static",
        fn=lambda sr: synth_vowel_velocity(
            120.0, 1.0, sr, formants=[(500, 80), (1500, 100), (2500, 120)]
        ),
        truth={"f1_steps": None},
    ),
    dict(
        test=23,
        label="velocity_stepped_f1",
        fn=stepped_f1_velocity,
        truth={"f1_steps_hz": [400, 800, 400, 800], "seg_s": 0.3},
    ),
    # Test 24 - drr_hf_lf_slope_ratio (fn returns (sig, vad_end_s))
    *[
        dict(
            test=24,
            label=lab,
            fn=(lambda sr, lf=lf, hf=hf, s=s: synth_decay_tail_drr(lf, hf, 1.0, sr, seed=s)),
            truth={"lf_decay": lf, "hf_decay": hf},
            returns_tuple=True,
        )
        for lab, lf, hf, s in (
            ("drr_hf_fast", 0.0005, 0.01, 1),
            ("drr_equal", 0.005, 0.005, 2),
            ("drr_lf_fast", 0.01, 0.0005, 3),
        )
    ],
    # Test 25 - mic_fingerprint_score / spectral_floor_var
    dict(
        test=25,
        label="floor_consistent",
        fn=lambda sr: synth_silent_frame_pattern(1.0, sr, True, seed=1),
        truth={"consistent": True},
    ),
    dict(
        test=25,
        label="floor_inconsistent",
        fn=lambda sr: synth_silent_frame_pattern(1.0, sr, False, seed=2),
        truth={"consistent": False},
    ),
    # Test 26 - shimmer_local / hnr_mean
    *[
        dict(
            test=26,
            label=f"shimmer_{s}",
            fn=(lambda sr, s=s: synth_vowel_with_shimmer(120.0, 2.0, sr, shimmer_pct=s, seed=1)),
            truth={"shimmer_pct_nominal": s},
        )
        for s in (0.005, 0.02, 0.05, 0.0)
    ],
    # Test 27 - cpps (clean, three noise levels from ONE rng, pure noise)
    dict(
        test=27,
        label="cpps_clean",
        fn=lambda sr: synth_clean_vowel_cpps(
            120.0, 2.0, sr, formants=[(700, 80), (1220, 90), (2600, 100)], seed=1
        ),
        truth={"expected": "highest CPPS"},
    ),
    *[
        dict(
            test=27,
            label=f"cpps_noise_{lvl}",
            fn=(
                lambda sr, i=i: cpps_noisy_series(
                    synth_clean_vowel_cpps(
                        120.0, 2.0, sr, formants=[(700, 80), (1220, 90), (2600, 100)], seed=1
                    )
                )[i]
            ),
            truth={"noise_sd": lvl},
        )
        for i, lvl in enumerate((0.05, 0.15, 0.3))
    ],
    dict(test=27, label="cpps_pure_noise", fn=cpps_pure_noise, truth={"expected": "lowest CPPS"}),
]


def suite_signals(sr: int, legacy: bool = False):
    """Yield (test, label, signal, truth) for every SUITE entry at rate sr.
    legacy=True reproduces the original call sites exactly (fixed-rate entries use legacy_sr)."""
    for e in SUITE:
        rate = e.get("legacy_sr", sr) if legacy else sr
        try:
            out = e["fn"](rate)
        except ValueError as exc:
            # A generator that cannot be BUILT at this rate (e.g. a band-pass edge at or above
            # Nyquist -> scipy.butter raises) is a construction limit, not a MARE result. Yield it
            # with signal=None so the runner records it as not-constructible instead of crashing.
            yield e["test"], e["label"], None, dict(
                e["truth"],
                test=e["test"],
                label=e["label"],
                sr=rate,
                rate_dependent=e.get("rate_dependent", True),
                nyquist_limited=True,
                constructible=False,
                construction_error=f"{type(exc).__name__}: {exc}",
            )
            continue
        extra = {}
        if e.get("returns_tuple"):
            out, second = out
            extra["vad_end_s"] = second
        truth = dict(
            e["truth"],
            **extra,
            test=e["test"],
            label=e["label"],
            sr=rate,
            rate_dependent=e.get("rate_dependent", True),
            nyquist_limited=rate < e.get("min_sr", 0),
            constructible=True,
            signal_sha256=_sha(np.asarray(out)),
        )
        yield e["test"], e["label"], out, truth


# ============================================================================================
# KLATTGRID FORMANT VOWELS - the validated formant ground truth (MARE_DATA_DICTIONARY f2_mean /
# f3_mean resolution, 2026-08-26). Replaces the cascaded-biquad formant assets for Test 3.
# Needs parselmouth (imported lazily so the rest of this module stays numpy/scipy only).
#
# Two renders, recorded explicitly because they are NOT the same signal:
#   make_klatt_vowel_legacy16k : plain "To Sound" (44.1 kHz) + Praat "Resample... 16000 50" - exactly
#                                what _klattgrid_mare_targets_test.py did. Reproduces those numbers.
#   make_klatt_vowel           : NATIVE render at any rate via "To Sound (special)..." with the
#                                explicit settings in KLATT_SPECIAL below. Plain "To Sound" uses
#                                internal settings that could not be reproduced bit-exactly through
#                                "To Sound (special)" (best match: corr 0.92, 2026-09-26 probe), so
#                                native assets are a NEW, documented render - not a copy of the old one.
#   Filter model is "Cascade" (Praat's Klatt cascade with proper per-formant gain), not parallel;
#   the dictionary's "parallel-style" wording should be read in that light.
#   MARE F1-F3 error on native renders (2026-09-26): 2-56 Hz at 8/16/22.05/44.1/48 kHz, i.e. within
#   ~2x the f0/4 (30 Hz) literature baseline.
# ============================================================================================
KLATT_VOWELS = {  # name: (F1, F2, F3) Hz - MARE's original vowel targets
    "schwa-like": (500.0, 1500.0, 2500.0),
    "open-like": (700.0, 1220.0, 2600.0),
    "close-like": (300.0, 2200.0, 2900.0),
}
KLATT_FIXED = dict(
    f0=120.0,
    duration=1.0,
    b1=80.0,
    b2=90.0,
    b3=100.0,
    f4_offset=900.0,
    bandwidth_fraction=0.05,
    formant_frequency_interval=1100.0,
)
# Argument order discovered from Praat 6.1.38 (parselmouth 0.4.7), 31 args.
KLATT_SPECIAL = dict(
    time_range=(0.0, 0.0),
    scale_peak=True,
    voicing=True,
    flutter=True,
    double_pulsing=True,
    collision_phase=True,
    spectral_tilt=True,
    flow_function="Powers in tiers",
    flow_derivative=True,
    aspiration=True,
    breathiness=True,
    filter_model="Cascade",
    oral_formant_range=(1, 10),
    nasal_formant_range=(1, 1),
    nasal_antiformant_range=(1, 1),
    tracheal_formant_range=(1, 1),
    tracheal_antiformant_range=(1, 1),
    delta_formant_range=(1, 1),
    delta_bandwidth_range=(1, 1),
    frication_formant_range=(1, 6),
    frication_bypass=True,
)


def _klattgrid(name: str, f1: float, f2: float, f3: float):
    from parselmouth.praat import call

    k = KLATT_FIXED
    return call(
        "Create KlattGrid from vowel...",
        name.replace("-", "_"),
        k["duration"],
        k["f0"],
        f1,
        k["b1"],
        f2,
        k["b2"],
        f3,
        k["b3"],
        f3 + k["f4_offset"],
        k["bandwidth_fraction"],
        k["formant_frequency_interval"],
    )


def make_klatt_vowel(name: str, sr: int) -> Tuple[np.ndarray, Dict]:
    """Native-rate KlattGrid vowel (float64, as rendered by Praat) + ground truth."""
    from parselmouth.praat import call

    f1, f2, f3 = KLATT_VOWELS[name]
    s = KLATT_SPECIAL
    snd = call(
        _klattgrid(name, f1, f2, f3),
        "To Sound (special)...",
        s["time_range"][0],
        s["time_range"][1],
        float(sr),
        s["scale_peak"],
        s["voicing"],
        s["flutter"],
        s["double_pulsing"],
        s["collision_phase"],
        s["spectral_tilt"],
        s["flow_function"],
        s["flow_derivative"],
        s["aspiration"],
        s["breathiness"],
        s["filter_model"],
        *s["oral_formant_range"],
        *s["nasal_formant_range"],
        *s["nasal_antiformant_range"],
        *s["tracheal_formant_range"],
        *s["tracheal_antiformant_range"],
        *s["delta_formant_range"],
        *s["delta_bandwidth_range"],
        *s["frication_formant_range"],
        s["frication_bypass"],
    )
    sig = snd.values[
        0
    ]  # float64 as Praat rendered it; writers cast (float32 cast here would flip 16-bit LSBs)
    truth = {
        "vowel": name,
        "F1_hz": f1,
        "F2_hz": f2,
        "F3_hz": f3,
        "F4_hz": f3 + KLATT_FIXED["f4_offset"],
        "f0_hz": KLATT_FIXED["f0"],
        "formant_method": "praat_klattgrid_native_to_sound_special",
        "klatt_fixed": KLATT_FIXED,
        "klatt_special": {
            k: list(v) if isinstance(v, tuple) else v for k, v in KLATT_SPECIAL.items()
        },
        "praat_rendered_sr": float(snd.sampling_frequency),
        "nyquist_limited": (f3 + KLATT_FIXED["f4_offset"]) >= sr / 2,
    }
    return sig, truth


def make_klatt_vowel_legacy16k(name: str) -> Tuple[np.ndarray, Dict]:
    """The 2026-08-26 validated render: plain To Sound (44.1 kHz) + Praat Resample to 16 kHz."""
    from parselmouth.praat import call

    f1, f2, f3 = KLATT_VOWELS[name]
    snd = call(call(_klattgrid(name, f1, f2, f3), "To Sound"), "Resample...", 16000, 50)
    return snd.values[0], {  # float64, see make_klatt_vowel
        "vowel": name,
        "F1_hz": f1,
        "F2_hz": f2,
        "F3_hz": f3,
        "formant_method": "praat_klattgrid_to_sound_44100_then_praat_resample_16000_prec50",
    }
