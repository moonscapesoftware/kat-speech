"""Creak and vocal fry: low, irregular and period-doubled pulse trains with known pulse times.

One property family: phonation below about 100 Hz, where every pitch tracker benchmarked in
validation dictionary 4.36 failed and no real-speech reference covers it. All signals are
pulse trains through the legacy resonators (voice-like spectrum); the pulse sidecar gives the
true glottal pulse instants.

  steady_creak     perfectly periodic at 40-90 Hz (whole-sample periods): F0 is exact.
  irregular_creak  periods drawn with 10-20 % spread around 60 Hz: F0 per period is exact,
                   but beyond the 5 % range where perturbation measures are reliable.
  doubled_creak    alternating long/short periods or strong/weak pulses: the pulse rate and
                   the pattern's repetition rate differ by 2x, so "the" F0 is ambiguous.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from kat_speech import perturbation as p

STEADY_F0S = (40.0, 50.0, 70.0, 90.0)
IRREGULAR_SPREADS = (0.10, 0.20)
IRREGULAR_SEEDS = (1, 2, 3)


def steady_creak(sr: int, f0: float, duration: float = 1.0):
    period = p.nearest_exact_period(sr, f0)
    train = p.exact_period_pulses(sr, period, duration)
    return p.render(train, p.LEGACY_RESONATORS), train


def irregular_pulses(sr: int, f0: float, spread: float, seed: int, duration: float = 1.0) -> p.PulseTrain:
    """Periods (1 + N(0, spread)) / f0, floored at 0.3 / f0, pulses at int(t * sr)."""
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    t, idx = 0.0, []
    while t < duration:
        i = int(t * sr)
        if i < n:
            idx.append(i)
        t += max(0.3, 1.0 + rng.normal(0, spread)) / f0
    indices = np.array(idx, dtype=np.int64)
    return p.PulseTrain(sr=sr, n_samples=n, indices=indices, amplitudes=np.ones(len(indices)))


def irregular_creak(sr: int, spread: float, seed: int, f0: float = 60.0):
    train = irregular_pulses(sr, f0, spread, seed)
    return p.render(train, p.LEGACY_RESONATORS), train


DOUBLED = {  # name: (period factors (long, short), amplitudes (strong, weak)), around 70 Hz pulse rate
    "periods_115_85": ((1.15, 0.85), (1.0, 1.0)),
    "amplitudes_100_60": ((1.0, 1.0), (1.0, 0.6)),
    "both": ((1.15, 0.85), (1.0, 0.6)),
}


def doubled_pulses(sr: int, name: str, rate: float = 70.0, duration: float = 1.0) -> p.PulseTrain:
    (fl, fs), (al, aw) = DOUBLED[name]
    base = sr / rate
    p1, p2 = int(round(fl * base)), int(round(fs * base))
    n = int(duration * sr)
    idx, amp, t, k = [], [], 0, 0
    while t < n:
        idx.append(t)
        amp.append(al if k % 2 == 0 else aw)
        t += p1 if k % 2 == 0 else p2
        k += 1
    return p.PulseTrain(sr=sr, n_samples=n, indices=np.array(idx, dtype=np.int64), amplitudes=np.array(amp))


def doubled_creak(sr: int, name: str):
    train = doubled_pulses(sr, name)
    return p.render(train, p.LEGACY_RESONATORS), train


def doubled_truth(train: p.PulseTrain) -> Dict:
    pair = int(train.indices[2] - train.indices[0])
    return {"pulse_rate_hz": 2 * train.sr / pair, "pattern_rate_hz": train.sr / pair,
            "f0_ambiguous": True,
            "note": "a tracker may report either the pulse rate or the pattern rate; neither is wrong by itself"}
