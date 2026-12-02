"""Pulse-train voices with known jitter and shimmer.

One property family: a periodic glottal pulse train whose period (jitter) or pulse amplitude
(shimmer) is perturbed by a seeded random draw, optionally passed through fixed resonators.

Cleanup step 1: the maths is copied from the frozen legacy generators
(`kat_speech._legacy.generators`: pulse_times, pulse_indices, resonant_filter,
synth_vowel_with_jitter, vowel_truth, synth_vowel_with_shimmer) so that every signal is
bit-identical to the old set. tests/test_perturbation_equivalence.py enforces that.
Truth fixes (realised shimmer, per-tool definitions, pulse sidecars) are a separate,
later change.

Pure functions only: explicit sample rate, fixed seeds, no file I/O, no globals mutated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.signal import lfilter

Resonators = Sequence[Tuple[float, float]]  # [(centre_hz, bandwidth_hz), ...]

# The three resonators of the legacy vowels. Used only for the report-only "vocal-tract effect"
# group: cascading them is not valid formant ground truth (use the KlattGrid vowels for that).
LEGACY_RESONATORS: Resonators = ((700.0, 80.0), (1220.0, 90.0), (2600.0, 120.0))

PULSE_LENGTH_S = 0.003  # length of the decaying pulse shape
PULSE_DECAY_S = 0.0008  # time constant of the pulse shape
PEAK = 0.7  # output peak after normalisation


@dataclass(frozen=True)
class PulseTrain:
    """The pulses actually written into a signal: sample positions and amplitudes."""

    sr: int
    n_samples: int
    indices: np.ndarray  # int64 sample positions
    amplitudes: np.ndarray  # float64, one per pulse


# --------------------------------------------------------------------------- pulse construction
def jittered_pulse_times(f0: float, duration: float, jitter_pct: float, seed: int) -> List[float]:
    """Continuous-time pulse instants; each period is drawn as (1 + N(0, jitter_pct)) / f0."""
    rng = np.random.default_rng(seed)
    t, times = 0.0, []
    while t < duration:
        times.append(t)
        period = 1.0 / f0
        if jitter_pct > 0:
            period = period + rng.normal(0, jitter_pct) * period
        t += period
    return times


def jittered_pulses(f0: float, duration: float, sr: int, jitter_pct: float, seed: int) -> PulseTrain:
    """Unit-amplitude pulses at int(t * sr) for every instant that falls inside the signal."""
    n = int(duration * sr)
    idx = [int(pt * sr) for pt in jittered_pulse_times(f0, duration, jitter_pct, seed)]
    indices = np.array([i for i in idx if i < n], dtype=np.int64)
    return PulseTrain(sr=sr, n_samples=n, indices=indices, amplitudes=np.ones(len(indices)))


def shimmered_pulses(f0: float, duration: float, sr: int, shimmer_pct: float, seed: int) -> PulseTrain:
    """Pulses on a fixed 1/f0 grid with amplitude 1 + N(0, shimmer_pct).

    The random draw happens only for pulses inside the signal, in time order, so the
    amplitudes match the legacy generator's RNG consumption exactly.
    """
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    t, times = 0.0, []
    while t < duration:
        times.append(t)
        t += 1.0 / f0
    indices, amplitudes = [], []
    for pt in times:
        i = int(pt * sr)
        if i < n:
            amp = 1.0
            if shimmer_pct > 0:
                amp += rng.normal(0, shimmer_pct)
            indices.append(i)
            amplitudes.append(amp)
    return PulseTrain(
        sr=sr, n_samples=n, indices=np.array(indices, dtype=np.int64), amplitudes=np.array(amplitudes)
    )


def exact_period_pulses(sr: int, period_samples: int, duration: float) -> PulseTrain:
    """Unit pulses exactly `period_samples` apart: perfectly periodic, F0 = sr / period_samples.

    No sample rounding, so jitter is exactly zero and F0 is known exactly. These qualify for
    Boersma's (1993) bound for perfectly periodic signals; the 1/f0-grid trains do not.
    """
    n = int(duration * sr)
    indices = np.arange(0, n, period_samples, dtype=np.int64)
    return PulseTrain(sr=sr, n_samples=n, indices=indices, amplitudes=np.ones(len(indices)))


def nearest_exact_period(sr: int, f0: float) -> int:
    """Whole-sample period closest to 1 / f0 at this rate."""
    return int(round(sr / f0))


def constant_amplitude(train: PulseTrain) -> PulseTrain:
    """Same pulse positions with every amplitude 1 (true shimmer exactly 0)."""
    return PulseTrain(sr=train.sr, n_samples=train.n_samples, indices=train.indices,
                      amplitudes=np.ones(len(train.indices)))


# --------------------------------------------------------------------------------- rendering
def resonate(sig: np.ndarray, f_hz: float, bw_hz: float, sr: int) -> np.ndarray:
    """Two-pole resonator with unity-ish gain numerator (1 - r)."""
    r = np.exp(-np.pi * bw_hz / sr)
    theta = 2 * np.pi * f_hz / sr
    return lfilter([1 - r], [1, -2 * r * np.cos(theta), r**2], sig)


def render(train: PulseTrain, resonators: Resonators = ()) -> np.ndarray:
    """Place the pulses, shape them, apply resonators in cascade, normalise to PEAK, float32."""
    sr = train.sr
    sig = np.zeros(train.n_samples)
    sig[train.indices] = train.amplitudes
    pulse_shape = np.exp(-np.arange(int(sr * PULSE_LENGTH_S)) / (sr * PULSE_DECAY_S))
    sig = np.convolve(sig, pulse_shape, mode="same")
    for f_hz, bw in resonators:
        sig = resonate(sig, f_hz, bw, sr)
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * PEAK
    return sig.astype(np.float32)


def jitter_signal(
    f0: float, duration: float, sr: int, jitter_pct: float, seed: int, resonators: Resonators = ()
) -> Tuple[np.ndarray, PulseTrain]:
    """A jittered pulse-train voice and the pulses that built it."""
    train = jittered_pulses(f0, duration, sr, jitter_pct, seed)
    return render(train, resonators), train


def shimmer_signal(
    f0: float, duration: float, sr: int, shimmer_pct: float, seed: int, resonators: Resonators = ()
) -> Tuple[np.ndarray, PulseTrain]:
    """A shimmered pulse-train voice and the pulses that built it."""
    train = shimmered_pulses(f0, duration, sr, shimmer_pct, seed)
    return render(train, resonators), train


# ------------------------------------------------------------------------------------ truth
def period_truth(train: PulseTrain) -> Dict[str, float]:
    """Realised F0 and Praat-definition local jitter from the integer pulse positions."""
    periods = np.diff(train.indices).astype(float)
    return {
        "n_pulses": int(len(train.indices)),
        "f0_realised_hz": float(train.sr / periods.mean()),
        "jitter_local_realised": float(np.mean(np.abs(np.diff(periods))) / periods.mean()),
        "period_cv_realised": float(periods.std() / periods.mean()),
    }
