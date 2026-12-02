"""Contract: no-valid-answer signals are what they claim; invariance pairs differ from their
reference only by the stated transform."""

from collections import Counter

import numpy as np
import pytest

from kat_speech import catalogue as c
from kat_speech import nulls as nl

SPECS = list(c.null_specs()) + list(c.invariance_specs())


def test_counts_and_roles():
    n = Counter((s.group, s.role) for s in SPECS)
    r = len(c.RATES)
    assert n[("no_valid_answer", "null")] == 4 * r
    assert n[("invariance_gain", "scored")] == 3 * 3 * r
    assert n[("invariance_dc", "scored")] == 3 * r
    assert n[("invariance_length", "scored")] == 2 * 2 * r
    ids = [s.id for s in c.all_specs()]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("sr", c.RATES)
def test_null_signals(sr):
    z, tz = nl.silence(sr)
    assert not z.any() and "pitch" in tz["invalid_measures"]
    f, tf = nl.noise_floor(sr)
    assert abs(tf["level_dbfs_rms_realised"] + 60) < 0.2
    d, _ = nl.dc_only(sr)
    assert np.all(d == np.float32(0.5))
    s, ts = nl.short_voiced(sr)
    assert len(s) == int(0.02 * sr) and ts["n_periods"] < 3


@pytest.mark.parametrize("sr", (8000, 44100))
def test_gain_pairs_are_scaled_references(sr):
    for s in (x for x in SPECS if x.sr == sr and x.group == "invariance_gain"):
        sig, rec = s.build()
        ref, _, _ = c._base(s.params["base"], sr)
        k = 10 ** (s.params["gain_db"] / 20)
        assert np.allclose(sig, np.asarray(ref, np.float64) * k, rtol=1e-6, atol=1e-9), s.id
        assert rec["reference_truth"] == c._base(s.params["base"], sr)[1]


def test_dc_and_length_pairs():
    for s in (x for x in SPECS if x.sr == 16000 and x.group in ("invariance_dc", "invariance_length")):
        sig, rec = s.build()
        if s.group == "invariance_dc":
            ref, _, _ = c._base(s.params["base"], 16000)
            assert np.allclose(sig - np.asarray(ref, np.float64), 0.01, atol=1e-6)
        else:
            assert len(sig) == int(s.params["duration"] * 16000)
            t = rec["reference_truth"]
            if s.params["base"] == "exact_period_120":
                assert t["praat_jitter"] == 0.0 and t["f0_exact_hz"] == 16000 / 133
            else:
                assert t["F1_hz"] == 500.0
