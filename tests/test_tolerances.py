"""Contract: derived tolerances behave as their derivations state, and every non-report-only
group in the catalogue has an entry in the release tolerance register."""

import tomllib
from importlib.resources import files

import numpy as np
import pytest

from kat_speech import catalogue as c
from kat_speech import tolerances as t


def _register():
    return tomllib.loads(files("kat_speech").joinpath("release_tolerances_v1.toml").read_text(encoding="utf-8"))


def test_every_judged_group_has_a_register_entry():
    reg = _register()["groups"]
    judged = {s.group for s in c.all_specs() if s.role != "report_only"}
    assert judged <= set(reg), sorted(judged - set(reg))
    for g, e in reg.items():
        assert e.get("basis") and e.get("value"), g


def test_slope_tolerance_numbers_and_scaling():
    v = t.slope_tolerance(150.0, 100.0, 1.5, 16000)
    assert v == pytest.approx(3 * (5e-4 * 150 + 150**2 / 16000) / 1.5)
    assert 2.5 < v < 3.5  # close to the suite's unsourced +/-3 Hz/s, now with a basis
    assert t.slope_tolerance(150.0, 100.0, 1.5, 8000) > v > t.slope_tolerance(150.0, 100.0, 1.5, 48000)


def test_slope_bound_holds_on_the_actual_pulse_glides():
    """Fit the slope on the TRUE per-period F0 of each glide: it must lie within the bound."""
    from kat_speech import pitch
    for sr in c.RATES:
        for a, b, d in pitch.GLIDES:
            tr = pitch.glide_pulses(a, b, d, sr)
            tt = tr.indices[:-1] / sr
            f0 = sr / np.diff(tr.indices)
            slope = np.polyfit(tt, f0, 1)[0]
            assert abs(slope - (b - a) / d) <= t.slope_tolerance(a, b, d, sr), (sr, a, b)


def test_voiced_frames_range():
    lo, hi = t.voiced_frames_range(1.0, 0.01, 0.04)
    assert (lo, hi) == (97, 101)


def test_window_leakage_is_small_beyond_guard_and_shrinks_with_fft_size():
    small = t.window_leakage("hann", 512, 16000, 100.0)
    big = t.window_leakage("hann", 2048, 16000, 100.0)
    assert 0 < big < small < 0.01
    assert t.window_leakage("hann", 512, 16000, 8000.0) < 1e-6


def test_npvi_tolerance():
    v = t.npvi_tolerance([0.3] * 6, 0.01)
    assert v == pytest.approx(100 / 5 * 5 * (4 * 0.01 / 0.6))  # equal intervals: 4h / (a + b) each
    assert t.npvi_tolerance([0.2, 0.4] * 3, 0.01) > 0
