"""High voices, the noise ladder and the level steps (added 2026-12-14)."""

from collections import Counter

import numpy as np
import pytest
import soundfile as sf

from kat_speech import catalogue as c
from kat_speech import formants as fm
from kat_speech import high_voice as hv
from kat_speech import level as lvl
from kat_speech import noise_ladder as nz

R = len(c.RATES)


def test_counts():
    n = Counter(s.group for s in c.all_specs())
    assert n["pitch_high"] == len(hv.HIGH_F0S) * R
    cells = len(hv.HIGH_F0S) * len(c.PERTURBATION_LEVELS) * len(hv.HIGH_SEEDS) * R
    assert n["jitter_high"] == n["shimmer_high"] == cells
    assert n["formants_high"] == len(hv.HIGH_VOWELS) * len(hv.HIGH_F0S) * R
    assert n["noise_snr"] == len(c.NOISE_BASES) * len(nz.SNRS_DB) * R
    assert n["level_steps"] == lvl.N_STEPS * R


def test_ids_still_unique():
    ids = [s.id for s in c.all_specs()]
    assert len(ids) == len(set(ids))


def test_high_pitch_truth_is_exact():
    for s in [s for s in c.high_voice_specs() if s.group == "pitch_high"]:
        sig, tr = s.build()
        truth = c.truth_for(s, tr)
        assert sig.dtype == np.float32 and len(sig) == tr.n_samples
        assert truth["praat_jitter"] == 0.0
        assert truth["f0_realised_hz"] == truth["f0_exact_hz"] == s.sr / s.params["period_samples"]
        assert abs(truth["f0_exact_hz"] - s.params["f0"]) / s.params["f0"] < 0.04  # nearest whole-sample period


def test_high_perturbation_roles_and_truth():
    for s in list(c.high_voice_specs())[::13]:
        if s.group not in ("jitter_high", "shimmer_high"):
            continue
        level = s.params.get("jitter", s.params.get("shimmer"))
        assert s.role == ("scored" if level > 0 else "report_only")
        sig, tr = s.build()
        truth = c.truth_for(s, tr)
        assert abs(truth["f0_realised_hz"] - s.params["f0"]) / s.params["f0"] < 0.05
        if s.group == "jitter_high" and level > 0:
            assert truth["praat_jitter"] > 0


def test_high_formant_tolerance_is_f0_over_4():
    for (vowel, f0), v in hv.high_vowels().items():
        assert v.f0 == f0 and fm.tolerance(v)["tolerance_hz"] == f0 / 4
        base = fm.HILLENBRAND_VOWELS[("children", vowel)]
        assert (v.f1, v.f2, v.f3, v.f4) == (base.f1, base.f2, base.f3, base.f4)


def test_noise_is_at_the_stated_snr_and_never_clips():
    x = np.sin(2 * np.pi * 120 * np.arange(16000) / 16000) * 0.7
    for snr in nz.SNRS_DB:
        y, rec = nz.add_white_noise(x, snr, seed=1)
        assert rec["snr_db_realised"] == pytest.approx(snr, abs=1e-6)
        assert np.max(np.abs(y)) <= nz.LIMIT + 1e-6 and y.dtype == np.float32


def test_noise_spec_carries_the_reference_truth():
    s = next(s for s in c.noise_specs() if s.sr == 16000 and s.params["base"] == "exact_period_120")
    y, rec = s.build()
    assert rec["reference_id"].startswith("pert/exact_period/sr16000/")
    assert rec["reference_truth"]["praat_jitter"] == 0.0 and rec["noise"]["snr_db_target"] == s.params["snr_db"]


def test_level_steps_are_exactly_6_02_db_in_float_and_16_bit(tmp_path):
    x = np.sin(2 * np.pi * 150 * np.arange(16000) / 16000) * 0.3 + 0.05 * np.sin(2 * np.pi * 1200 * np.arange(16000) / 16000)
    prev = prev16 = None
    for k in range(lvl.N_STEPS):
        y, rec = lvl.step(x, k)
        assert rec["rms_dbfs"] == pytest.approx(lvl.TOP_RMS_DBFS - k * lvl.STEP_DB, abs=1e-6)
        sf.write(str(tmp_path / f"{k}.wav"), y, 16000, subtype="PCM_16")
        y16, _ = sf.read(str(tmp_path / f"{k}.wav"))
        r16 = lvl.rms_dbfs(y16 - y16.mean())
        if prev is not None:
            assert prev - rec["rms_dbfs"] == pytest.approx(lvl.STEP_DB, abs=1e-6)
            assert prev16 - r16 == pytest.approx(lvl.STEP_DB, abs=1e-3)
        prev, prev16 = rec["rms_dbfs"], r16


def test_level_top_step_does_not_clip_on_the_vowel():
    pytest.importorskip("parselmouth")
    for sr in c.RATES:
        s = next(s for s in c.level_specs() if s.sr == sr and s.params["step"] == 0)
        y, rec = s.build()
        assert rec["peak"] < 0.99, (sr, rec["peak"])
