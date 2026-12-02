"""Transforms for invariance pairs: the same signal at another gain or with a DC offset.

One job: change a signal in a way that must not change a correct reading of voice
properties. The truth of a transformed signal is its reference signal's truth; the
tolerance is the class's own known-answer tolerance applied to the change between the two
readings (spec Part 2, decided 2026-12-01). Length variants are built by the families'
own generators at another duration and are listed in the catalogue.
"""

from __future__ import annotations

import numpy as np

GAINS_DB = (-6.0, -20.0, -40.0)  # relative to the reference (peak 0.7 for most families)
DC_OFFSET = 0.01


def apply_gain(sig: np.ndarray, gain_db: float) -> np.ndarray:
    return (np.asarray(sig, dtype=np.float64) * 10 ** (gain_db / 20)).astype(np.float32)


def add_dc(sig: np.ndarray, offset: float = DC_OFFSET) -> np.ndarray:
    return (np.asarray(sig, dtype=np.float64) + offset).astype(np.float32)
