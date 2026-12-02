"""Contract: the perturbation catalogue is complete, unique, deterministic and truthful."""

import hashlib
from collections import Counter

import numpy as np
import pytest

from kat_speech import catalogue as c
from kat_speech import perturbation_truth as t

SPECS = list(c.perturbation_specs())


def test_counts_per_group():
    n = Counter(s.group for s in SPECS)
    per_rate_cell = len(c.PERTURBATION_LEVELS) * len(c.SEEDS) * len(c.RATES)
    for g in ("jitter_pulses", "jitter_vocal_tract", "shimmer_pulses", "shimmer_vocal_tract"):
        assert n[g] == per_rate_cell
    leakage_grids = 2 + 3 * len(c.SEEDS)
    assert n["leakage_pulses"] == n["leakage_vocal_tract"] == leakage_grids * len(c.RATES)
    assert n["exact_period"] == len(c.EXACT_F0S) * len(c.RATES)


def test_ids_unique():
    ids = [s.id for s in SPECS]
    assert len(ids) == len(set(ids))


def test_roles_follow_the_spec():
    for s in SPECS:
        if "vocal_tract" in s.group or s.group.startswith("leakage"):
            assert s.role == "report_only", s.id
        if s.group in ("jitter_pulses", "shimmer_pulses"):
            level = s.params.get("jitter", s.params.get("shimmer"))
            assert s.role == ("scored" if level > 0 else "report_only"), s.id


@pytest.mark.parametrize("sr", c.RATES)
def test_every_spec_builds_deterministically(sr):
    for s in [s for s in SPECS if s.sr == sr][::7]:  # a spread sample per rate
        a, tr = s.build()
        b, _ = s.build()
        assert a.dtype == np.float32 and len(a) == tr.n_samples
        assert hashlib.sha256(a.tobytes()).digest() == hashlib.sha256(b.tobytes()).digest(), s.id


def test_exact_period_truth_is_exact():
    for s in [s for s in SPECS if s.group == "exact_period"]:
        _, tr = s.build()
        truth = c.truth_for(s, tr)
        assert truth["praat_jitter"] == 0.0
        assert truth["f0_realised_hz"] == s.params["f0_exact"] == s.sr / s.params["period_samples"]


def test_leakage_signals_have_zero_true_shimmer():
    for s in [s for s in SPECS if s.group.startswith("leakage")][::5]:
        _, tr = s.build()
        assert t.praat_shimmer(tr) == 0.0 and np.all(tr.amplitudes == 1.0)


def test_formant_catalogue():
    specs = list(c.formant_specs())
    n = Counter(s.group for s in specs)
    assert n["formants_legacy"] == 3 * len(c.RATES)
    assert n["formants_hillenbrand"] == 12 * len(c.RATES)
    assert all(s.role == "scored" and s.family == "form" for s in specs)
    ids = [s.id for s in c.all_specs()]
    assert len(ids) == len(set(ids))


def test_pitch_and_movement_catalogue():
    specs = list(c.pitch_specs()) + list(c.formant_movement_specs())
    n = Counter((s.group, s.role) for s in specs)
    r = len(c.RATES)
    assert n[("pitch_contour", "scored")] == 4 * r
    assert n[("pitch_pulse_glide", "scored")] == 3 * r  # derived tolerances since 2026-12-01
    assert n[("pitch_pulse_steady", "scored")] == 4 * r
    assert n[("formants_f2_movement", "ordering")] == 3 * r


def test_dict_truth_drops_sidecar_rows():
    s = next(x for x in c.pitch_specs() if x.group == "pitch_contour")
    sig, rec = s.build()
    assert "sidecar" in rec and "sidecar" not in c.truth_for(s, rec)
