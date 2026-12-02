"""Contract: perturbation truth behaves as its definitions require.

Cross-checks against the cross-tool audits (eGeMAPS truth values, DisVoice's own output)
live in _CUSTODIAN/verify_truth_port.py; results are recorded in docs/PROVENANCE.md.
"""

import numpy as np
import pytest

from kat_speech import perturbation as p
from kat_speech import perturbation_truth as t


def _exact_train(sr, period, n_pulses, amps=None):
    idx = np.arange(n_pulses, dtype=np.int64) * period
    a = np.ones(n_pulses) if amps is None else np.asarray(amps, float)
    return p.PulseTrain(sr=sr, n_samples=int(idx[-1] + period), indices=idx, amplitudes=a)


def test_exact_periods_and_amplitudes_give_zero():
    tr = _exact_train(16000, 160, 200)  # exactly 100 Hz
    assert t.praat_jitter(tr) == 0.0
    assert t.praat_shimmer(tr) == 0.0
    assert t.disvoice_jitter(tr) == pytest.approx(0.0, abs=1e-9)  # 1/period rounding
    assert t.disvoice_shimmer(tr) == pytest.approx(0.0, abs=1e-9)
    assert t.egemaps_shimmer_db(tr, 100.0) == 0.0


def test_praat_shimmer_toy_case():
    tr = _exact_train(16000, 160, 3, amps=[1.0, 1.2, 1.0])
    assert t.praat_shimmer(tr) == pytest.approx(0.2 / (3.2 / 3))


def test_praat_shimmer_is_about_1_13_times_nominal():
    _, tr = p.shimmer_signal(120.0, 60.0, 16000, 0.02, seed=7)  # about 7,200 pulses
    assert t.praat_shimmer(tr) / 0.02 == pytest.approx(2 / np.sqrt(np.pi), rel=0.03)


def test_praat_jitter_matches_period_truth():
    _, tr = p.jitter_signal(120.0, 1.0, 44100, 0.02, seed=3)
    assert t.praat_jitter(tr) == p.period_truth(tr)["jitter_local_realised"]


@pytest.mark.parametrize("sr", [16000, 44100])
def test_rendered_peaks_sit_where_the_sidecar_says(sr):
    sig, tr = p.shimmer_signal(120.0, 0.5, sr, 0.0, seed=1)
    rows = t.pulse_sidecar(tr)
    assert len(rows) == len(tr.indices)
    for r in rows[1:-1]:  # interior pulses: the waveform peaks exactly at peak_sample
        lo, hi = r["peak_sample"] - 5, r["peak_sample"] + 6
        assert lo + int(np.argmax(sig[lo:hi])) == r["peak_sample"]


def test_dc_fraction_is_the_rendered_mean():
    sig, tr = p.shimmer_signal(120.0, 2.0, 16000, 0.02, seed=1)
    # the rendered float32 signal is the same waveform scaled to PEAK / its max
    sr = tr.sr
    raw = np.zeros(tr.n_samples)
    raw[tr.indices] = tr.amplitudes
    kern = np.exp(-np.arange(t.pulse_shape_length(sr)) / (sr * p.PULSE_DECAY_S))
    shaped = np.convolve(raw, kern, mode="same")
    scale = p.PEAK / (np.max(np.abs(shaped)) + 1e-8)
    assert t.dc_fraction(tr) * scale == pytest.approx(float(np.mean(sig.astype(np.float64))), rel=1e-6)
    # and close to the simple estimate used in the audit (edge clipping only)
    simple = tr.amplitudes.sum() * kern.sum() / tr.n_samples
    assert t.dc_fraction(tr) == pytest.approx(simple, rel=0.01)
