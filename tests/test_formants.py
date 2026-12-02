"""Contract: the Hillenbrand vowel set and formant truth behave as the spec requires."""

import numpy as np

from kat_speech import formants as f


def test_twelve_hillenbrand_vowels_with_ordered_formants():
    assert len(f.HILLENBRAND_VOWELS) == 12
    for v in f.HILLENBRAND_VOWELS.values():
        assert 0 < v.f0 < v.f1 < v.f2 < v.f3 < v.f4


def test_tolerance_rule():
    men = f.HILLENBRAND_VOWELS[("men", "ah")]
    child = f.HILLENBRAND_VOWELS[("children", "iy")]
    assert f.tolerance(men)["tolerance_hz"] == 60.0
    assert f.tolerance(child)["tolerance_hz"] == child.f0 / 4


def test_in_band_flags_at_8k():
    child = f.HILLENBRAND_VOWELS[("children", "iy")]  # F3 3702 Hz, F4 4572 Hz
    t = f.truth(child, 8000)
    assert t["in_band"] == {"F1": True, "F2": True, "F3": False, "F4": False}
    assert t["nyquist_limited"] is True
    assert all(f.truth(child, 44100)["in_band"].values())


def test_renders_are_finite_and_deterministic():
    v = f.HILLENBRAND_VOWELS[("women", "uw")]
    a, b = f.render(v, 16000), f.render(v, 16000)
    assert np.isfinite(a).all() and np.array_equal(a, b) and len(a) == 16000
