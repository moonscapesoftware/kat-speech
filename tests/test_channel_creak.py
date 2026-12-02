"""Contract: channel faults are exactly what their truth says, in the written 16-bit files too;
creak signals have the stated pulse structure."""

import warnings
from collections import Counter

import numpy as np
import pytest
import soundfile as sf

from kat_speech import build as b
from kat_speech import catalogue as c
from kat_speech import channel as ch
from kat_speech import creak as ck

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    try:
        import audioop  # removed in Python 3.13; used here only as an independent check
    except ImportError:  # pragma: no cover
        audioop = None


@pytest.mark.skipif(audioop is None, reason="audioop not available")
@pytest.mark.parametrize("law", ["mu", "a"])
def test_g711_matches_cpython_audioop_for_every_16bit_value(law):
    enc = ch.linear2ulaw if law == "mu" else ch.linear2alaw
    dec = ch.ulaw2linear if law == "mu" else ch.alaw2linear
    lin2, two_lin = (audioop.lin2ulaw, audioop.ulaw2lin) if law == "mu" else (audioop.lin2alaw, audioop.alaw2lin)
    vals = np.arange(-32768, 32768, dtype=np.int16)
    ref_codes = np.frombuffer(lin2(vals.tobytes(), 2), dtype=np.uint8)
    ours = np.array([enc(int(v)) for v in vals], dtype=np.uint8)
    assert np.array_equal(ours, ref_codes)
    ref_dec = np.frombuffer(two_lin(bytes(range(256)), 2), dtype=np.int16)
    assert np.array_equal(np.array([dec(u) for u in range(256)]), ref_dec)


@pytest.mark.parametrize("law", ["mu", "a"])
def test_coded_integers_land_in_the_16bit_file_exactly(tmp_path, law):
    x = c._schwa(8000)
    y, truth = ch.g711(x, law)
    b.write_wav(tmp_path / "f.wav", y, 8000, "16bit")
    got, _ = sf.read(str(tmp_path / "f.wav"), dtype="int16")
    expect = np.round(y * ch.SCALE).astype(np.int16)
    assert np.array_equal(expect / ch.SCALE, y)  # the float signal is on the 16-bit grid
    assert np.array_equal(got, expect)
    assert len(np.unique(got)) == truth["distinct_levels_used"] <= 256


def test_clipping_rate_in_float_and_in_the_file(tmp_path):
    for r in c.CLIP_RATES:
        y, truth = ch.clip_to_rate(c._schwa(16000), r)
        assert abs(truth["clipping_rate_realised"] - r) <= 2 / len(y)
        b.write_wav(tmp_path / "c.wav", y, 16000, "16bit")
        got, _ = sf.read(str(tmp_path / "c.wav"), dtype="int16")
        n_full = int(np.sum(np.abs(got.astype(np.int32)) >= 32767))
        assert n_full == round(truth["clipping_rate_realised"] * len(y))
        assert np.array_equal(got.astype(np.float64) / ch.SCALE, y)  # float and 16-bit files agree


def test_dc_offset_truth():
    for o in c.DC_OFFSETS:
        y, truth = ch.add_dc_offset(c._schwa(16000), o)
        assert truth["dc_offset_realised"] == pytest.approx(o + truth["base_mean"])


@pytest.mark.parametrize("sr", c.RATES)
def test_creak_structure(sr):
    for f0 in ck.STEADY_F0S:
        _, tr = ck.steady_creak(sr, f0)
        assert len(set(np.diff(tr.indices))) == 1  # perfectly periodic
    for name in ck.DOUBLED:
        _, tr = ck.doubled_creak(sr, name)
        t = ck.doubled_truth(tr)
        assert t["pulse_rate_hz"] == pytest.approx(2 * t["pattern_rate_hz"])
        assert 60 < t["pulse_rate_hz"] < 80
    _, tr = ck.irregular_creak(sr, 0.20, 1)
    per = np.diff(tr.indices)
    assert per.std() / per.mean() > 0.1  # far beyond the 5 % reliable range


def test_catalogue_counts():
    n = Counter((s.group, s.role) for s in list(c.channel_specs()) + list(c.creak_specs()))
    r = len(c.RATES)
    assert n[("clipping", "scored")] == 3 * r and n[("dc_offset", "scored")] == 3 * r
    assert n[("codec_lattice", "ordering")] == 3 * r
    assert n[("creak_steady", "scored")] == 4 * r
    assert n[("creak_irregular", "report_only")] == 6 * r and n[("creak_doubled", "report_only")] == 3 * r
