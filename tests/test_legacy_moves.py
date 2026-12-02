"""Contract: every legacy signal moved into a property module is identical to the frozen
generator's output at every rate, with the same truth, and fails to build exactly where the
legacy generator could not build it."""

import numpy as np
import pytest

from calset import catalogue as c
from calset import perturbation as p
from calset._legacy import generators as g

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
        assert np.array_equal(np.asarray(new_sig), np.asarray(old_sig)), s.id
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
            assert all(old_truth[k] == v for k, v in rec.items()), s.id
        else:
            assert p.period_truth(rec)["jitter_local_realised"] == old_truth["jitter_local_realised"]


def test_dropped_signals_are_absent():
    labels = {s.params.get("label") for s in SPECS}
    assert not labels & {"mdct_spike0.2", "mdct_control", "periodic_100hz_1s", "gaussian_100k"}
