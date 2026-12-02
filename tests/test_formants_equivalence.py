"""Contract: kat_speech.formants renders the legacy KlattGrid vowels bit for bit at every rate,
and records the same formant truth."""

import numpy as np
import pytest

from kat_speech import formants as f
from kat_speech._legacy import generators as g

RATES = (8000, 16000, 22050, 44100, 48000)


@pytest.mark.parametrize("sr", RATES)
@pytest.mark.parametrize("name", list(f.LEGACY_VOWELS))
def test_legacy_vowels_identical(sr, name):
    old_sig, old_truth = g.make_klatt_vowel(name, sr)
    v = f.LEGACY_VOWELS[name]
    new_sig = f.render(v, sr)
    assert new_sig.dtype == old_sig.dtype and np.array_equal(new_sig, old_sig)
    t = f.truth(v, sr)
    for k in ("F1_hz", "F2_hz", "F3_hz", "F4_hz", "f0_hz", "nyquist_limited"):
        assert t[k] == old_truth[k], k


def test_render_settings_match_legacy():
    from kat_speech import klattgrid
    assert klattgrid.RENDER == g.KLATT_SPECIAL
