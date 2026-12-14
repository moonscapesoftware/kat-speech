"""Spectral tilt group (added 2026-12-14): exact construction, strictly ordered truth."""

import numpy as np
import pytest

from kat_speech import catalogue as c
from kat_speech import spectral_tilt as st


@pytest.mark.parametrize("sr", c.RATES)
def test_harmonic_levels_fall_by_the_tilt_per_octave(sr):
    for tilt in st.TILTS_DB_PER_OCT:
        a = st.amplitudes(np.array([1, 2, 4, 8]), tilt)
        assert np.allclose(np.diff(20 * np.log10(a)), tilt)
    assert st.harmonics(sr)[-1] * st.F0 <= min(st.TOP_HZ, st.NYQUIST_FRACTION * sr)


@pytest.mark.parametrize("sr", c.RATES)
def test_truth_is_strictly_ordered(sr):
    t = [st.tilt_truth(sr, k) for k in st.TILTS_DB_PER_OCT]
    for key, rising in (("alpha_ratio_db", True), ("hammarberg_db", True),
                        ("slope_0_500_db_per_hz", False), ("slope_500_1500_db_per_hz", False)):
        v = [x[key] for x in t]
        assert all((b > a) if rising else (b < a) for a, b in zip(v, v[1:])), (key, v)


def test_flat_tilt_values_by_hand():
    t = st.tilt_truth(48000, 0.0)
    assert t["alpha_ratio_db"] == pytest.approx(10 * np.log10(9 / 36))  # 9 harmonics below 1 kHz, 36 in 1-5 kHz
    assert t["hammarberg_db"] == pytest.approx(0.0) and t["slope_0_500_db_per_hz"] == pytest.approx(0.0)


@pytest.mark.parametrize("sr", c.RATES)
def test_signal_spectrum_matches_the_construction(sr):
    x, truth = st.tilt_signal(sr, -6.0)
    assert x.dtype == np.float32 and np.max(np.abs(x)) == pytest.approx(st.PEAK, rel=1e-6)
    spec = np.abs(np.fft.rfft(x.astype(np.float64)))  # 1 s at whole-Hz harmonics: every harmonic on a bin
    h = st.harmonics(sr)
    lv = 20 * np.log10(spec[(h * st.F0).astype(int)])
    assert np.allclose(lv - lv[0], 20 * np.log10(st.amplitudes(h, -6.0)), atol=1e-3)


def test_catalogue_entries():
    s = [s for s in c.all_specs() if s.group == "spectral_tilt"]
    assert len(s) == len(st.TILTS_DB_PER_OCT) * len(c.RATES) and {x.role for x in s} == {"ordering"}
