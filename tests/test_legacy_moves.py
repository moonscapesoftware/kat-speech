"""Contract: every legacy signal moved into a property module is identical to the frozen
generator's output at every rate, with the same truth, and fails to build exactly where the
legacy generator could not build it."""

import numpy as np
import pytest

from kat_speech import catalogue as c
from kat_speech import legacy_catalogue as lc
from kat_speech import perturbation as p
from kat_speech._legacy import generators as g

RATES = c.RATES
SPECS = list(c.legacy_suite_specs())


def _legacy_suite(sr):
    return {label: (sig, truth) for _, label, sig, truth in g.suite_signals(sr)}


@pytest.mark.parametrize("sr", RATES)
def test_suite_moves_identical(sr):
    legacy = _legacy_suite(sr)
    checked = not_built = 0
    rows = [x for x in SPECS if x.sr == sr and "label" in x.params]
    for s in rows:
        old_sig, old_truth = legacy[s.params["label"]]
        if old_sig is None:
            with pytest.raises(ValueError):
                s.build()
            not_built += 1
            continue
        new_sig, rec = s.build()
        assert np.asarray(new_sig).dtype == np.asarray(old_sig).dtype, s.id
        if s.params["label"] in lc.LEVEL_CHANGES:  # deliberate level change: same signal, scaled
            old_sig, gain = lc.rescale(old_sig, lc.LEVEL_CHANGES[s.params["label"]])
            assert rec["level_change"]["gain_from_legacy"] == gain, s.id
        assert np.array_equal(np.asarray(new_sig), np.asarray(old_sig)), s.id
        if s.params["label"] not in lc.TRUTH_CHANGES:  # deliberate truth changes are tested below
            for k, v in rec.items():
                if k in old_truth:
                    assert old_truth[k] == v, (s.id, k)
        checked += 1
    assert checked + not_built == len(rows) == 45
    assert not_built == (7 if sr == 8000 else 0)  # GNE and decay tails need a band above 4 kHz


@pytest.mark.parametrize("sr", RATES)
def test_noise_and_vowel_moves_identical(sr):
    for s in (x for x in SPECS if x.sr == sr and x.group in ("band_noise", "legacy_resonator_vowels")):
        sig, rec = s.build()
        if s.group == "band_noise":
            stem = s.id.rsplit("/", 1)[1]
        else:
            jit = s.params["jitter"]
            stem = (f"vowel_f0-{int(s.params['f0'])}_clean_formants-700-1220-2600" if jit == 0
                    else f"vowel_f0-120_jitter-{str(jit).replace('.', 'p')}_formants-700-1220-2600")
        old_sig, old_truth = g.build(stem, sr)
        assert np.array_equal(sig, old_sig), s.id
        if s.group == "band_noise":
            assert all(old_truth[k] == v for k, v in rec.items() if k != "power_centroid_hz"), s.id
        else:
            assert p.period_truth(rec)["jitter_local_realised"] == old_truth["jitter_local_realised"]


def test_dropped_signals_are_absent():
    labels = {s.params.get("label") for s in SPECS}
    assert not labels & {"mdct_spike0.2", "mdct_control", "periodic_100hz_1s", "gaussian_100k"}


def _spec(label, sr):
    return next(x for x in SPECS if x.sr == sr and x.params.get("label") == label)


def test_alias_share_is_zero_where_the_band_cannot_exist():
    for sr in RATES:
        sig, rec = _spec("two_band_alias0.6", sr).build() if sr >= 32000 else (None, None)
        gate_sig, gate = _spec("two_band_alias_gate", sr).build()
        expected = 0.3 if sr >= 32000 else 0.0
        assert gate["alias_share_realised"] == expected
        x = np.asarray(gate_sig, dtype=np.float64)
        f = np.fft.rfftfreq(len(x), 1 / sr)
        p = np.abs(np.fft.rfft(x)) ** 2
        share = p[f >= 12000].sum() / p.sum()
        assert abs(share - expected) < 1e-6, (sr, share)


def test_teager_identity_holds_on_the_signal():
    for sr in RATES:
        sig, rec = _spec("teo_smooth_500hz", sr).build()
        x = np.asarray(sig, dtype=np.float64)
        teo = x[1:-1] ** 2 - x[:-2] * x[2:]
        assert np.allclose(teo, rec["teager_value"], rtol=1e-5, atol=1e-7), sr


def test_cpps_snr_truth_matches_the_written_noise():
    for sr in (16000, 44100):
        clean, _ = _spec("cpps_clean", sr).build()
        rng = np.random.default_rng(2)  # the series' own generator, drawn in level order
        for lvl in (0.05, 0.15, 0.3):
            noisy, rec = _spec(f"cpps_noise_{lvl}", sr).build()
            noise = rng.normal(0, lvl, len(clean))
            s = clean + noise
            rebuilt = (s / (np.max(np.abs(s)) + 1e-8) * 0.7).astype(np.float32)
            assert np.array_equal(rebuilt, noisy)  # these draws are the noise in the file
            snr = 10 * np.log10(np.mean(np.asarray(clean, np.float64) ** 2) / np.mean(noise**2))
            assert np.isclose(rec["snr_db_realised"], snr) and rec["hnr_truth_db"] == rec["snr_db_realised"]
            assert rec["hnr_scored"] == (0 <= rec["snr_db_realised"] <= 40)
        snrs = [_spec(f"cpps_noise_{l}", sr).build()[1]["snr_db_realised"] for l in (0.05, 0.15, 0.3)]
        assert snrs[0] > snrs[1] > snrs[2]


def test_band_noise_centroid_is_the_whole_signal_centroid():
    for sr in (16000, 48000):
        s = next(x for x in SPECS if x.sr == sr and x.id.endswith("noise_white_cutoff-4000"))
        sig, rec = s.build()
        assert 100.0 < rec["power_centroid_hz"] < 2000.0  # carrier at 100 Hz pulls below cutoff / 2


def test_level_changes_cover_exactly_the_clipping_signals():
    full = 32767 / 32768
    for sr in RATES:
        legacy = _legacy_suite(sr)
        released = {row[3] for row in lc.SUITE_ROWS}  # dropped legacy signals are not checked
        clipping = {lab for lab, (sig, _) in legacy.items() if lab in released
                    and sig is not None and np.max(np.abs(np.asarray(sig, np.float64))) > full}
        assert clipping == set(lc.LEVEL_CHANGES), sr


def test_no_native_signal_reaches_full_scale():
    """Every float signal must survive the 16-bit write unclipped (peak below 32767/32768)."""
    full = 32767 / 32768
    for s in c.all_specs():
        try:
            sig, _ = s.build()
        except (ValueError, ImportError):
            continue
        assert np.max(np.abs(np.asarray(sig, np.float64))) <= full, s.id

