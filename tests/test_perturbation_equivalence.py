"""Contract: kat_speech.perturbation reproduces the legacy pulse-train signals bit for bit.

Covers every rate of the set, the jitter and shimmer levels and seeds used by the calibration
suite and the cross-tool fair re-runs, with and without the legacy resonators.
"""

import numpy as np
import pytest

from kat_speech import perturbation as p
from kat_speech._legacy import generators as g

RATES = (8000, 16000, 22050, 44100, 48000)
LEVELS = (0.0, 0.005, 0.02, 0.05)
JITTER_SEEDS = (42, 1, 2, 3, 4, 5, 6, 7, 8, 9)  # fair jitter re-run
SHIMMER_SEEDS = tuple(range(1, 11))  # fair shimmer re-run (suite uses seed 1)


@pytest.mark.parametrize("sr", RATES)
@pytest.mark.parametrize("resonators", [(), p.LEGACY_RESONATORS], ids=["pulses", "resonators"])
def test_jitter_signals_identical(sr, resonators):
    legacy_formants = list(resonators) or None
    for jp in LEVELS:
        for seed in JITTER_SEEDS:
            new, _ = p.jitter_signal(120.0, 1.0, sr, jp, seed, resonators)
            old = g.synth_vowel_with_jitter(120.0, 1.0, sr, jp, legacy_formants, seed)
            assert new.dtype == old.dtype and np.array_equal(new, old), (sr, jp, seed)


@pytest.mark.parametrize("sr", RATES)
def test_clean_vowel_f0s_identical(sr):
    for f0 in (100.0, 120.0, 150.0, 220.0):
        new, _ = p.jitter_signal(f0, 1.0, sr, 0.0, 42, p.LEGACY_RESONATORS)
        old = g.synth_vowel_with_jitter(f0, 1.0, sr, 0.0, g.LEGACY_VOWEL_FORMANTS, 42)
        assert np.array_equal(new, old), (sr, f0)


@pytest.mark.parametrize("sr", RATES)
def test_shimmer_signals_identical(sr):
    for s in LEVELS:
        for seed in SHIMMER_SEEDS:
            new, _ = p.shimmer_signal(120.0, 2.0, sr, s, seed)
            old = g.synth_vowel_with_shimmer(120.0, 2.0, sr, shimmer_pct=s, seed=seed)
            assert new.dtype == old.dtype and np.array_equal(new, old), (sr, s, seed)


@pytest.mark.parametrize("sr", RATES)
def test_period_truth_matches_legacy(sr):
    keys = ("n_pulses", "f0_realised_hz", "jitter_local_realised", "period_cv_realised")
    for jp in LEVELS:
        for seed in JITTER_SEEDS:
            _, train = p.jitter_signal(120.0, 1.0, sr, jp, seed)
            old = g.vowel_truth(120.0, 1.0, sr, jp, seed)
            new = p.period_truth(train)
            assert all(new[k] == old[k] for k in keys), (sr, jp, seed)
            assert np.array_equal(train.indices, g.pulse_indices(120.0, 1.0, sr, jp, seed))
