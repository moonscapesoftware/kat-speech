"""Contract: contour formulas and their published truth agree."""

import numpy as np

from kat_speech import formants as fm
from kat_speech import pitch


def test_contour_formulas():
    c = pitch.CONTOURS
    assert c["steady_120"].f0(0.7) == 120.0
    assert c["glide_100_160"].f0(2.0) == 160.0
    assert np.isclose(c["vibrato_140_10_1p5"].f0(1 / 6), 150.0)  # quarter period of 1.5 Hz
    assert np.isclose(c["vibrato_220_15_2"].f0(0.125), 235.0)


def test_tier_points_are_the_formula_every_ms():
    sig, truth = pitch.contour_voice("vibrato_140_10_1p5", 16000)
    rows = truth["sidecar"]["rows"]
    assert len(rows) == 2001 and rows[1]["time_s"] == 0.001
    c = pitch.CONTOURS["vibrato_140_10_1p5"]
    assert all(r["f0_hz"] == float(c.f0(r["time_s"])) for r in rows[::97])
    assert np.isfinite(sig).all() and len(sig) == 32000


def test_f2_movement_truth():
    _, truth = fm.f2_movement_voice("f2_glide_800hz_s", 16000)
    rows = truth["sidecar"]["rows"]
    assert rows[0]["f2_hz"] == 1000.0 and np.isclose(rows[-1]["f2_hz"], 2280.0)
