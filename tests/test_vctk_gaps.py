"""Known gaps cut into real speech (kat_speech.human.vctk_gaps).

The construction tests run on a synthetic stand-in (a pulse-train 'utterance'); the build test
runs on the four VCTK clips when KAT_VCTK_GAPS_SRC points at them, and is skipped otherwise.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from kat_speech.human import vctk_gaps as vg

SR = 48000


def utterance(seconds=6.0, f0=120.0, seed=0):
    """Speech-like stand-in: a pulse train with a slow level wobble, always loud enough to cut."""
    n = int(seconds * SR)
    x = np.zeros(n)
    x[:: int(SR / f0)] = 1.0
    x = np.convolve(x, np.exp(-np.arange(200) / 40.0))[:n]
    wob = 0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * np.arange(n) / SR + seed)
    return 0.3 * x * wob / np.max(np.abs(x))


def test_points_are_inside_speech_apart_and_away_from_the_ends():
    y = utterance()
    pts = vg.insertion_points(y, SR)
    assert len(pts) == vg.N_GAPS and pts == sorted(pts)
    assert min(np.diff(pts)) >= vg.SEPARATION_S - 1e-9
    assert pts[0] >= vg.EDGE_S and pts[-1] <= len(y) / SR - vg.EDGE_S


def test_no_point_next_to_silence():
    y = utterance()
    y[int(2.0 * SR): int(3.0 * SR)] = 0.0          # a natural pause from 2 to 3 s
    for t in vg.insertion_points(y, SR):
        assert not (2.0 - vg.GUARD_S - 0.01 < t < 3.0 + vg.GUARD_S + 0.01)


def test_too_short_a_clip_fails_loud():
    with pytest.raises(ValueError):
        vg.insertion_points(utterance(seconds=1.5), SR)


@pytest.mark.parametrize("kind", vg.FILLS)
def test_gap_truth_is_exact_and_speech_is_untouched(kind):
    y = utterance()
    pts = vg.insertion_points(y, SR)
    sig, truth = vg.with_gaps(y, SR, pts, list(vg.LONG_S), kind)
    assert len(sig) == len(y) + sum(int(round(d * SR)) for d in vg.LONG_S)
    for g, d in zip(truth, vg.LONG_S):
        a, b = int(round(g["start_s"] * SR)), int(round(g["end_s"] * SR))
        assert b - a == int(round(d * SR))
        inside = sig[a:b]
        assert (inside == 0).all() if kind == "zeros" else abs(np.sqrt(np.mean(inside ** 2)) - vg.FLOOR_RMS) < 0.2 * vg.FLOOR_RMS
    # removing the gaps gives back the source exactly
    keep = np.ones(len(sig), bool)
    for g in truth:
        keep[int(round(g["start_s"] * SR)): int(round(g["end_s"] * SR))] = False
    assert np.array_equal(sig[keep], y)


def test_background_level_is_what_the_record_says():
    y = utterance()
    for lvl in vg.BACKGROUND_DB:
        sig, bg = vg.with_background(y, SR, lvl, seed=1)
        noise = sig / bg["gain_applied"] - y
        got = 20 * np.log10(np.sqrt(np.mean(noise ** 2)))
        assert got == pytest.approx(bg["peak_frame_db"] - lvl, abs=0.1)
        assert np.max(np.abs(sig)) <= 0.99 + 1e-12


def test_every_variant_has_a_group_and_role():
    v = vg.variants("p226", utterance(), SR)
    groups = {(g, r) for _, g, r, _, _ in v}
    assert groups == {("lead_silence_real", "reference"), ("lead_silence_real", "scored"),
                      ("gaps_real", "scored"), ("gaps_real_short", "report_only"),
                      ("gaps_real_background", "report_only")}
    assert len(v) == 1 + 2 * len(vg.FILLS) + len(vg.BACKGROUND_DB) + len(vg.LEAD_S)


SRC = os.environ.get("KAT_VCTK_GAPS_SRC")


@pytest.mark.skipif(not SRC, reason="set KAT_VCTK_GAPS_SRC to the folder holding the four VCTK clips")
def test_build_is_pinned_and_byte_identical(tmp_path):
    a = vg.build(Path(SRC), tmp_path / "a")
    b = vg.build(Path(SRC), tmp_path / "b")
    ra = [json.loads(x) for x in (a / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    rb = [json.loads(x) for x in (b / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["sha256"] for r in ra] == [r["sha256"] for r in rb]
    assert len(ra) == 4 * 12 and (a / "LICENCE.txt").exists()
    assert {r["source"]["sha256"] for r in ra} == set(vg.SHA256.values())
    for r in ra:
        y, sr = sf.read(str(a / r["file"]))
        assert sr == 48000 and np.max(np.abs(y)) <= 1.0
