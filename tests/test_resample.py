"""Resampled companion set: chains, paths, truth inheritance and byte-reproducibility."""

import json
import shutil

import pytest
import soundfile as sf

from kat_speech import build as b
from kat_speech import catalogue as c
from kat_speech import resample as rs

HAVE_FFMPEG = shutil.which("ffmpeg") is not None


def test_pairs_match_v1_chains():
    assert rs.PAIRS == ((48000, 8000), (48000, 16000), (48000, 22050), (48000, 44100), (16000, 44100), (16000, 48000))


def test_target_path_mirrors_native_layout():
    p = rs.target_path("native/form/formants_hillenbrand/sr48000/children-iy_16bit.wav", 48000, 8000)
    assert str(p) == "resampled/from48000_to8000/form/formants_hillenbrand/children-iy_16bit.wav"


def test_rate_note_flags_formants_above_new_nyquist():
    assert rs.rate_note({"F1_hz": 500, "F4_hz": 3700}, 8000) is not None
    assert rs.rate_note({"F1_hz": 500, "F4_hz": 3500}, 16000) is None
    assert rs.rate_note({"n_pulses": 120}, 8000) is None


def _specs():
    want = {"form/legacy/sr48000/schwa-like", "form/legacy/sr48000/close-like", "pert/exact_period/sr16000/p133",
            "null/no_valid_answer/sr48000/silence"}
    specs = [s for s in c.all_specs() if s.id in want]
    return specs


@pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg not installed")
def test_resampled_set_records_and_reproducibility(tmp_path):
    specs = _specs()
    assert len(specs) == 4
    r1 = b.write_set(specs, tmp_path, "r1", ffmpeg="")
    r2 = b.write_set(specs, tmp_path, "r2", ffmpeg="")
    recs = [json.loads(l) for l in (r1 / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    res = [r for r in recs if r.get("set") == "resampled"]
    n48 = sum(1 for s in specs if s.sr == 48000)
    n16 = sum(1 for s in specs if s.sr == 16000)
    assert len(res) == 4 * n48 + 2 * n16
    for r in res:
        f = r1 / r["files"][0]["file"]
        info = sf.info(str(f))
        assert info.samplerate == r["sr"] and info.subtype == "PCM_16" and info.channels == 1
        src = next(x for x in recs if x["id"] == r["source_id"])
        assert r["truth"] == src["truth"] and r["truth_refers_to"].endswith(f"{src['sr']} Hz")
        assert f.read_bytes() == (r2 / r["files"][0]["file"]).read_bytes()  # byte-reproducible
    by_id = {r["id"]: r for r in res}
    assert "rate_note" not in by_id["form/legacy/sr48000/schwa-like/from48000_to8000"]  # F4 3400 < 3600 Hz
    assert "F4_hz" in by_id["form/legacy/sr48000/close-like/from48000_to8000"]["rate_note"]  # F4 3800 >= 3600 Hz
    hdr = json.loads((r1 / "manifest_header.json").read_text(encoding="utf-8"))
    assert hdr["counts"]["resampled_files"] == len(res) and "libswresample" in hdr["resampling"]["ffmpeg"]["libswresample"]


def test_no_ffmpeg_means_no_resampled_set(tmp_path):
    root = b.write_set(_specs()[:1], tmp_path, "plain")
    assert not (root / "resampled").exists()
    assert json.loads((root / "manifest_header.json").read_text(encoding="utf-8"))["resampling"] is None
