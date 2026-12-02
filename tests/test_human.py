"""Human tier: pinned checksum lists, verified copy/fetch, and nothing called truth.

The two build tests use the local corpus copies when present and skip otherwise, so the suite
runs offline on any machine.
"""

import json
import os
from collections import Counter
from pathlib import Path

import pytest

from kat_speech.human import hillenbrand as hb
from kat_speech.human import ptdb

PTDB_ROOT = Path(os.environ.get("CALSET_PTDB", r"D:\Dataset Archive\Reference_Corpora\ptdb_tug\SPEECH DATA"))
H95_ZIP = Path(os.environ.get("CALSET_H95_ZIP", r"D:\Dataset Archive\Reference_Corpora\hillenbrand_1995"
                              r"\hillenbrand_et_al_1995-6dd44decc8ef5b537cbb54732a3b00c8fa652e65\h95-alldata.zip"))


def test_hillenbrand_checksum_list_is_complete():
    rows = hb.expected_files()
    assert len(rows) == len({r["token"] for r in rows}) == 1668
    assert Counter(r["token"][0] for r in rows) == {"m": 540, "w": 576, "b": 324, "g": 228}
    assert {r["sr"] for r in rows} == {"16000"}
    assert hb.COMMIT in hb.SOURCE["url"] and len(hb.COMMIT) == 40


def test_hillenbrand_refuses_a_wrong_archive(tmp_path):
    with pytest.raises(ValueError, match="pinned checksum"):
        hb.extract(b"not the archive", tmp_path)
    assert not (tmp_path / "hillenbrand_1995").exists()


def test_ptdb_subset_list_is_every_speaker_both_sentences():
    rows = ptdb.subset_files()
    assert len(rows) == 120
    keys = Counter((r["speaker"], r["sentence"]) for r in rows)
    assert len(keys) == 40 and set(keys.values()) == {3}
    assert Counter(r["sex"] for r in rows) == {"female": 60, "male": 60}
    assert {r["sr"] for r in rows if r["kind"] != "ref"} == {"48000"}


@pytest.mark.skipif(not PTDB_ROOT.exists(), reason="PTDB-TUG not available locally")
def test_ptdb_subset_builds_byte_identical_with_licence(tmp_path):
    out = ptdb.build_subset(PTDB_ROOT, tmp_path)
    recs = [json.loads(l) for l in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 40
    assert all(r["role"] == "report_only" and r["reference"]["kind"] == "reference_not_truth" for r in recs)
    assert "truth" not in json.dumps(recs).replace("reference_not_truth", "")
    assert "Open Database License" in (out / "LICENCE.txt").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        ptdb.build_subset(PTDB_ROOT, tmp_path)


@pytest.mark.skipif(not H95_ZIP.exists(), reason="Hillenbrand archive not available locally")
def test_hillenbrand_extracts_and_verifies_from_local_copy(tmp_path):
    out = hb.fetch(tmp_path, H95_ZIP)
    assert len(list(out.rglob("*.wav"))) == 1668
    assert (out / "vowdata.dat").exists() and "Not redistributed" in (out / "POINTER.txt").read_text()


VCTK_CLIP = Path(os.environ.get("CALSET_VCTK_CLIP", Path(__file__).resolve().parents[1] / "_CUSTODIAN" / "p226_016_mic1.flac"))


def test_vctk_padding_maths():
    import numpy as np
    from kat_speech.human import vctk
    y = np.ones(48000 * 2)
    v = {name: (sig, truth) for name, sig, truth in vctk.variants(y, 48000)}
    assert set(v) == {"orig", "pad1s_zeros", "pad1s_floor_m60dbfs", "pad3s_zeros", "pad3s_floor_m60dbfs"}
    sig, truth = v["pad3s_zeros"]
    assert len(sig) == 48000 * 5 and not sig[96000:].any()
    assert truth["speech_ratio_factor"] == pytest.approx(2 / 5)
    floor = v["pad1s_floor_m60dbfs"][0][96000:]
    assert 20 * np.log10(np.sqrt(np.mean(floor ** 2))) == pytest.approx(-60, abs=0.2)


@pytest.mark.skipif(not VCTK_CLIP.exists(), reason="VCTK p226_016 clip not available locally")
def test_vctk_build_pinned_and_reproducible(tmp_path):
    from kat_speech.human import vctk
    a = vctk.build(VCTK_CLIP, tmp_path / "a")
    b = vctk.build(VCTK_CLIP, tmp_path / "b")
    ra = (a / "manifest.jsonl").read_text(encoding="utf-8")
    assert ra == (b / "manifest.jsonl").read_text(encoding="utf-8")  # byte-identical rebuild
    recs = [json.loads(l) for l in ra.splitlines()]
    assert len(recs) == 5 and "Attribution 4.0 International" in (a / "LICENCE.txt").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="pinned"):
        bad = tmp_path / "bad.flac"
        bad.write_bytes(VCTK_CLIP.read_bytes()[:-1] + b"\0")
        vctk.build(bad, tmp_path / "c")
