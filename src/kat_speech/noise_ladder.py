"""Known-answer voices with white noise at a stated SNR: how far does a reading drift?

One job: add seeded white Gaussian noise so that the realised signal-to-noise ratio, measured
on the whole clip (mean signal power over mean noise power), is the target. The voice's own
truth is unchanged and travels with the file as reference_truth. If the noisy clip would leave
[-0.99, 0.99], the whole clip is scaled down (the ratio is unchanged) and the gain recorded, so
the 16-bit copy never clips. Report-only: no tolerance is claimed for noisy readings.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

SNRS_DB = (30.0, 20.0, 10.0)
LIMIT = 0.99


def add_white_noise(sig: np.ndarray, snr_db: float, seed: int) -> Tuple[np.ndarray, Dict]:
    x = np.asarray(sig, dtype=np.float64)
    p_sig = float(np.mean(x ** 2))
    noise = np.random.default_rng(seed).normal(0.0, 1.0, len(x))
    noise *= np.sqrt(p_sig / 10 ** (snr_db / 10) / np.mean(noise ** 2))  # realised SNR = target exactly
    y = x + noise
    gain = 1.0
    if np.max(np.abs(y)) > LIMIT:
        gain = LIMIT / float(np.max(np.abs(y)))
        y, x, noise = y * gain, x * gain, noise * gain
    y32 = y.astype(np.float32)
    realised = 10 * np.log10(np.mean(x ** 2) / np.mean(noise ** 2))
    return y32, {"snr_db_target": snr_db, "snr_db_realised": float(realised),
                 "snr_definition": "whole-clip mean signal power / mean noise power, before float32 rounding",
                 "noise": "white Gaussian", "noise_seed": seed, "gain_applied": gain}
