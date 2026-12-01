"""Contract: build writes exactly what the manifest says, reproducibly, with no personal paths."""

import csv
import getpass
import json

import numpy as np
import pytest
import soundfile as sf

from calset import build as b
from calset import catalogue as c


def _sample_specs():
    want = {
        "pert/jitter_pulses/sr16000/j0.020/s01",
        "pert/shimmer_vocal_tract/sr44100/s0.005/s03",
        "pert/exact_period/sr8000/p67",
        "pert/leakage_pulses/sr22050/rounding",
        "form/hillenbrand/sr16000/children-iy",
    }
    specs = [s for s in c.all_specs() if s.id in want]
    assert len(specs) == len(want)
    return specs


def test_build_writes_what_the_manifest_records(tmp_path):
    root = b.write_set(_sample_specs(), tmp_path, "t1")
    recs = [json.loads(line) for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 5
    for r in recs:
        for f in r["files"]:
            p = root / f["file"]
            assert b.sha256_file(p) == f["sha256"]
            info = sf.info(str(p))
            assert info.samplerate == r["sr"] and info.channels == 1
            assert info.subtype == ("FLOAT" if f["bits"] == "32bitfloat" else "PCM_16")
        spec = next(s for s in _sample_specs() if s.id == r["id"])
        x, _ = sf.read(str(root / r["files"][0]["file"]), dtype="float32")
        assert np.array_equal(x, np.asarray(spec.build()[0], dtype=np.float32))  # float file = signal
        if r["family"] == "pert":
            rows = list(csv.DictReader((root / r["pulses"]["file"]).open(encoding="utf-8")))
            assert len(rows) == r["truth"]["n_pulses"]
        else:
            assert "pulses" not in r and r["truth"]["F1_hz"] > 0


def test_rebuild_is_identical(tmp_path):
    r1 = b.write_set(_sample_specs(), tmp_path, "a")
    r2 = b.write_set(_sample_specs(), tmp_path, "b")
    m1 = [json.loads(x) for x in (r1 / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    m2 = [json.loads(x) for x in (r2 / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert m1 == m2


def test_sets_are_immutable(tmp_path):
    b.write_set(_sample_specs()[:1], tmp_path, "same")
    with pytest.raises(FileExistsError):
        b.write_set(_sample_specs()[:1], tmp_path, "same")


def test_no_personal_or_absolute_paths(tmp_path):
    root = b.write_set(_sample_specs(), tmp_path, "clean")
    text = (root / "manifest.jsonl").read_text(encoding="utf-8") + (root / "manifest_header.json").read_text(
        encoding="utf-8"
    )
    assert str(tmp_path) not in text
    assert getpass.getuser() not in text
    assert ":\\" not in text and ":/" not in text.replace("https:/", "")
