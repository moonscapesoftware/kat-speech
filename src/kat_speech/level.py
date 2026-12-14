"""Level steps: the same vowel at five levels, each exactly half the amplitude of the one before.

One job: scale a voice so its RMS is a stated dBFS, then halve it four times. Halving is exact
in floating point, so any power-based level measure (RMS, intensity, energy, in dB) must read
the same step between neighbours, 20 log10 2 = 6.0206 dB, whatever its window or frame rate:
every frame of the quieter file is the louder file's frame times 0.5. Truth also records the
realised RMS in dBFS and, for tools that read samples as pascals (Praat), in dB re 20 uPa.
Loudness measures on a compressive scale (sones, eGeMAPS loudness) are judged on order only.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

TOP_RMS_DBFS = -16.0
N_STEPS = 5
STEP_DB = 20 * np.log10(2.0)
P_REF = 2e-5  # 20 micropascals


def rms_dbfs(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(10 * np.log10(np.mean(x ** 2)))


def to_top(sig: np.ndarray) -> np.ndarray:
    x = np.asarray(sig, dtype=np.float64)
    return x * 10 ** ((TOP_RMS_DBFS - rms_dbfs(x)) / 20)


def step(sig: np.ndarray, k: int) -> Tuple[np.ndarray, Dict]:
    """Level k (0 = loudest): the top-level voice times 0.5 ** k, as float32."""
    top = to_top(sig).astype(np.float32)
    y = top
    for _ in range(k):
        y = y * np.float32(0.5)  # exact: halving changes only the exponent
    r = rms_dbfs(y)
    return y, {"step": k, "rms_dbfs": r, "rms_db_re_20upa": r - 20 * np.log10(P_REF),
               "step_from_previous_db": None if k == 0 else float(STEP_DB),
               "amplitude_factor_from_top": 0.5 ** k, "peak": float(np.max(np.abs(y)))}
