"""The second engine: LF source maths, exact periods, GCI sidecars, cross-engine twins."""

import numpy as np
import pytest

from kat_speech import catalogue as c
from kat_speech import formants as fm
from kat_speech import lf


@pytest.mark.parametrize("rd", lf.RD_LEVELS)
def test_lf_flow_returns_to_zero_and_excitation_is_minus_one(rd):
    tm = lf.lf_timing(rd, 1 / 120)
    # closed-form balance: open-phase area + return-phase area = 0
    wg = np.pi / tm.tp
    tb = tm.t0 - tm.te
    open_a = tm.e0 * lf._open_area(tm.alpha, wg, tm.te)
    ret_a = -(1 / (tm.eps * tm.ta)) * ((1 - np.exp(-tm.eps * tb)) / tm.eps - tb * np.exp(-tm.eps * tb))
    assert open_a + ret_a == pytest.approx(0.0, abs=1e-12)
    # E(te) = -Ee = -1 from both sides, and eps solves its defining equation
    assert tm.e0 * np.exp(tm.alpha * tm.te) * np.sin(wg * tm.te) == pytest.approx(-1.0)
    assert tm.eps * tm.ta == pytest.approx(1 - np.exp(-tm.eps * tb))
    # the sampled period integrates to ~0 (sampling error only)
    one = lf.lf_period(tm, 400, 48000)
    assert abs(one.sum()) < 0.02 * np.abs(one).sum() / 10


def test_source_h1_h2_rises_with_rd():
    vals = [lf.h1_h2_source_db(rd) for rd in lf.RD_LEVELS]
    assert all(b > a for a, b in zip(vals, vals[1:]))
    for sr in c.RATES:  # and at every rate in the set, at the realised F0
        f0 = sr / round(sr / 120.0)
        vals = [lf.h1_h2_source_db(rd, sr, f0) for rd in lf.RD_LEVELS]
        assert all(b > a for a, b in zip(vals, vals[1:]))


def test_source_is_exactly_periodic():
    src, tm, starts = lf.lf_source(16000, 133, 1.0, 1.0)
    assert len(src) == 133 * len(starts)
    assert np.array_equal(src[:133], src[133:266])


def test_gci_sidecar_matches_construction():
    v = fm.HILLENBRAND_VOWELS[("men", "ah")]
    y, truth = lf.lf_vowel(v, 16000)
    rows = truth["sidecar"]["rows"]
    period = truth["lf"]["period_samples"]
    assert len(rows) == len(y) // period
    gaps = np.diff([r["gci_time_s"] for r in rows])
    assert np.allclose(gaps, period / 16000)
    assert rows[0]["gci_time_s"] == pytest.approx(truth["lf"]["te_s"])


def test_unrealisable_formants_left_out_and_flagged():
    v = fm.HILLENBRAND_VOWELS[("women", "iy")]  # F4 4353 Hz is above 8 kHz-rate Nyquist
    _, truth = lf.lf_vowel(v, 8000)
    assert 4353.0 not in truth["formants_realised_hz"]
    assert truth["nyquist_limited"] is True


def test_cascade_has_unity_gain_at_dc():
    y, _ = lf.cascade(np.ones(20000), 16000, [(500, 80), (1500, 90), (2500, 100)])
    assert y[-1] == pytest.approx(1.0, rel=1e-9)


def test_lf_specs_twins_exist_and_truth_drops_the_sidecar():
    ids = {s.id for s in c.all_specs()}
    lf_specs = list(c.lf_specs())
    assert len(lf_specs) == len(c.RATES) * (3 + 12 + len(lf.RD_LEVELS))
    for s in lf_specs:
        if s.group == "lf_formants":
            sig, rec = s.build()
            assert rec["cross_engine_twin"] in ids
            assert "sidecar" not in c.truth_for(s, rec)
            assert np.isfinite(sig).all() and np.max(np.abs(sig)) == pytest.approx(lf.PEAK)
            break


def test_lf_module_does_not_import_parselmouth():
    import ast, inspect
    tree = ast.parse(inspect.getsource(lf))
    names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert "parselmouth" not in names | mods


def test_lf_vowel_builds_with_parselmouth_blocked(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "parselmouth", None)  # any import of it now raises
    monkeypatch.setitem(sys.modules, "parselmouth.praat", None)
    y, truth = lf.lf_vowel(fm.LEGACY_VOWELS["open-like"], 16000)
    assert truth["formant_method"] == "numpy_lf_klatt_cascade" and np.isfinite(y).all()


def test_upper_formants_follow_klattgrid_layout():
    v = fm.LEGACY_VOWELS["schwa-like"]
    f = lf._formant_list(v)
    assert len(f) == lf.MAX_ORAL_FORMANTS
    assert [round(x[0]) for x in f[4:]] == [4500, 5600, 6700, 7800, 8900, 10000]
    assert all(abs(bw - v.bandwidth_fraction * fr) < 1e-9 for fr, bw in f[3:])
    assert len(lf._formant_list(v, upper_formants=False)) == 4


def test_vowels_at_8k_are_unchanged_by_upper_formants():
    # every formant above F4 lies above Nyquist at 8 kHz, so the audio must not move (LF-01)
    v = fm.LEGACY_VOWELS["schwa-like"]
    new, _ = lf.lf_vowel(v, 8000)
    old, _ = lf.lf_vowel(v, 8000, upper_formants=False)
    assert np.array_equal(new, old)


def test_upper_formants_change_the_audio_not_the_truth():
    v = fm.LEGACY_VOWELS["schwa-like"]
    new, t_new = lf.lf_vowel(v, 48000)
    old, t_old = lf.lf_vowel(v, 48000, upper_formants=False)
    assert not np.allclose(new, old)
    for k in ("F1_hz", "F2_hz", "F3_hz", "F4_hz", "tolerance", "in_band"):
        assert t_new[k] == t_old[k]
    assert t_new["cascade_upper_formants"] is True and t_old["cascade_upper_formants"] is False
    assert len(t_new["formants_realised_hz"]) > len(t_old["formants_realised_hz"]) == 4


def test_rd_voice_keeps_the_f1_f4_cascade():
    _, truth = lf.rd_voice(48000, 1.0, fm.LEGACY_VOWELS["schwa-like"])
    assert truth["cascade_upper_formants"] is False
