"""Contract: pulse glides and steady pulse voices are bit-identical to the legacy t18 / t19
signals at every rate. (The KlattGrid contour voices are checked against the frozen 4.68
script by _CUSTODIAN/verify_pitch_port.py; see docs/PROVENANCE.md.)"""

import numpy as np
import pytest

from kat_speech import perturbation as p
from kat_speech import pitch
from kat_speech._legacy import generators as g

RATES = (8000, 16000, 22050, 44100, 48000)


@pytest.mark.parametrize("sr", RATES)
def test_glides_identical(sr):
    for a, b, d in pitch.GLIDES:
        new, _ = pitch.glide_signal(a, b, d, sr)
        old = g.synth_f0_declining(a, b, d, sr, seed=1)
        assert new.dtype == old.dtype and np.array_equal(new, old), (sr, a, b, d)


@pytest.mark.parametrize("sr", RATES)
def test_steady_pulse_voices_identical(sr):
    for d in pitch.STEADY_DURATIONS:
        new, _ = p.jitter_signal(120.0, d, sr, 0.0, 1)
        old = g.synth_steady_vowel_vf(120.0, d, sr, seed=1)
        assert np.array_equal(new, old), (sr, d)
