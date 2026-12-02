"""Voices with known F0: steady and moving contours.

One property family: the fundamental frequency over time.

  Contour voices   Praat KlattGrid voice (schwa-like formants) whose pitch tier is set every
                   1 ms from a formula: steady 120 Hz, linear glide 100 -> 160 Hz, vibrato
                   140 +/- 10 Hz at 1.5 Hz, vibrato 220 +/- 15 Hz at 2 Hz (validation dictionary
                   4.68). Flutter forced to 0. Truth is the formula, published as parameters plus
                   the exact tier points given to Praat, so any tool can sample it at its own
                   frame times (spec Part 2).
  Pulse glides     pulse train whose instantaneous F0 moves linearly (legacy t18), and steady
                   pulse trains of different lengths (legacy t19); bit-identical to the frozen
                   generator. Their tolerances still need a written derivation (spec Part 2).

Formulas are evaluated with exactly the expressions of the frozen 4.68 script, so the tier
values, and therefore the renders, are identical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from kat_speech import formants as fm
from kat_speech import perturbation as p

CONTOUR_VOICE = fm.KlattVowel("contour", 120.0, 500.0, 1500.0, 2500.0, 3400.0, duration=2.0,
                              source="schwa-like formants, validation dictionary 4.68")


@dataclass(frozen=True)
class Contour:
    kind: str  # steady | linear | vibrato
    a: float  # steady F0, glide start, or vibrato centre (Hz)
    b: float = 0.0  # glide slope (Hz/s) or vibrato depth (Hz)
    rate_hz: float = 0.0  # vibrato rate

    def f0(self, t):
        if self.kind == "steady":
            return self.a + 0.0 * t
        if self.kind == "linear":
            return self.a + self.b * t
        return self.a + self.b * np.sin(2 * np.pi * self.rate_hz * t)

    def describe(self) -> Dict:
        if self.kind == "steady":
            return {"kind": "steady", "f0_hz": self.a}
        if self.kind == "linear":
            return {"kind": "linear", "start_hz": self.a, "slope_hz_per_s": self.b}
        return {"kind": "vibrato", "centre_hz": self.a, "depth_hz": self.b, "rate_hz": self.rate_hz}


CONTOURS = {
    "steady_120": Contour("steady", 120.0),
    "glide_100_160": Contour("linear", 100.0, 30.0),
    "vibrato_140_10_1p5": Contour("vibrato", 140.0, 10.0, 1.5),
    "vibrato_220_15_2": Contour("vibrato", 220.0, 15.0, 2.0),
}


def contour_voice(name: str, sr: int) -> Tuple[np.ndarray, Dict]:
    c = CONTOURS[name]
    v = CONTOUR_VOICE
    points = [(t, c.f0(t)) for t in fm.tier_times(v.duration)]
    sig = fm.render(v, sr, f0_points=points, zero_flutter=True)
    truth = {
        "f0_contour": c.describe(),
        "duration_s": v.duration,
        "formants_hz": [v.f1, v.f2, v.f3, v.f4],
        "tolerance": {
            "per_frame_relative": 5.0e-4,
            "basis": "Boersma 1993 (periodic signals); moving contours add a window term "
                     "0.5 max|F''| (W/2)^2 + max F (max|F'| W/(2 min F))^2 for analysis window W "
                     "(validation dictionary 4.68)",
        },
        "sidecar": {"name": "f0_tier", "rows": [{"time_s": float(t), "f0_hz": float(hz)} for t, hz in points]},
    }
    return sig, truth


# ------------------------------------------------------------------------------- pulse glides
GLIDES = ((150.0, 100.0, 1.5), (100.0, 150.0, 1.5), (120.0, 120.0, 1.0))  # legacy t18
STEADY_DURATIONS = (0.5, 1.0, 2.0, 3.0)  # legacy t19


def glide_pulses(f0_start: float, f0_end: float, duration: float, sr: int) -> p.PulseTrain:
    """Unit pulses whose spacing follows a linearly changing instantaneous F0."""
    n = int(duration * sr)
    t, times = 0.0, []
    while t < duration:
        times.append(t)
        t += 1.0 / (f0_start + (f0_end - f0_start) * (t / duration))
    idx = [int(pt * sr) for pt in times]
    indices = np.array([i for i in idx if i < n], dtype=np.int64)
    return p.PulseTrain(sr=sr, n_samples=n, indices=indices, amplitudes=np.ones(len(indices)))


def glide_signal(f0_start: float, f0_end: float, duration: float, sr: int):
    train = glide_pulses(f0_start, f0_end, duration, sr)
    return p.render(train), train
