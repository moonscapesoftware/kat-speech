"""Room signals: decay tails with different low- and high-band decay rates.

Cleanup step: every function below is copied character for character from the frozen legacy
generators (only two private truth helpers are renamed to public names). Signals are proved
identical to calset_2026-09-26_v1 at all five rates by tests/test_legacy_moves.py. Truth fixes
and tolerance derivations are separate, later changes (spec Part 2).
"""

from __future__ import annotations

from typing import Dict, List, Tuple  # noqa: F401  (used in copied annotations)

import numpy as np

# moved verbatim from kat_speech._legacy.generators L661 (function body unchanged)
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
