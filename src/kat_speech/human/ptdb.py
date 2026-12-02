"""PTDB-TUG subset: every speaker, the two sentences every speaker read (TIMIT sa1, sa2).

20 speakers (10 female, 10 male) x 2 sentences = 40 utterances, each with three files:
microphone speech (48 kHz), laryngograph (48 kHz) and the corpus reference pitch (.f0).
Same text across all speakers, so a tool can be compared across voices on identical material.

The .f0 reference is RAPT (ESPS method in WaveSurfer) run on the high-pass filtered
laryngograph signal, 32 ms window, 10 ms hop; columns: pitch (Hz), voicing probability,
local RMS, peak normalised cross-correlation (PTDB-TUG report, section 7.2). It is a
reference, not construction truth. Role in KAT-Speech: report_only.

Licence: the subset is a derivative of a database under the Open Database License 1.0, so it
is offered under ODbL 1.0 (contents under the Database Contents License 1.0), in its own
folder, separate from the synthetic set. Citation required:
  Pirker, Wohlmayr, Petrik & Pernkopf (2011), A Pitch Tracking Corpus with Evaluation on
  Multipitch Tracking Scenario, Interspeech 2011, 1509-1512.

  python -m kat_speech.human.ptdb <PTDB "SPEECH DATA" folder> <dest>
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
from importlib.resources import files
from pathlib import Path
from typing import Dict, List

SENTENCES = {"sa1": "She had your dark suit in greasy wash water all year.",
             "sa2": "Don't ask me to carry an oily rag like that."}
REF_COLUMNS = ["pitch_hz", "voicing_probability", "rms", "peak_normalised_xcorr"]
REF_FRAME = {"window_s": 0.032, "hop_s": 0.010, "method": "RAPT (WaveSurfer esps) on filtered laryngograph"}
LICENCE_NOTE = """This folder is a subset of PTDB-TUG (Pitch Tracking Database from Graz University
of Technology), SPSC Laboratory, TU Graz.

PTDB-TUG is made available under the Open Database License 1.0:
http://opendatacommons.org/licenses/odbl/1.0/
Rights in individual contents are licensed under the Database Contents License 1.0:
http://opendatacommons.org/licenses/dbcl/1.0/

This subset is a derivative database and is offered under the same terms (ODbL 1.0).
It is NOT covered by the licence of the rest of the calibration set.

Changes: selection only (sentences sa1 and sa2 for all 20 speakers). Files are byte-identical
to the originals; SHA-256 of each is in manifest.jsonl.

Cite: G. Pirker, M. Wohlmayr, S. Petrik and F. Pernkopf, "A Pitch Tracking Corpus with
Evaluation on Multipitch Tracking Scenario", Interspeech 2011, pp. 1509-1512.
Source: https://www.spsc.tugraz.at/databases-and-tools/ptdb-tug-pitch-tracking-database-from-graz-university-of-technology.html
"""


def subset_files() -> List[Dict[str, str]]:
    text = files("kat_speech.human").joinpath("ptdb_subset_files.csv").read_text(encoding="utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def build_subset(speech_data: Path, dest: Path) -> Path:
    """Copy the subset byte-for-byte from a PTDB-TUG 'SPEECH DATA' folder, verifying each file."""
    out = Path(dest) / "ptdb_tug_subset"
    if out.exists():
        raise FileExistsError(f"{out} exists; choose an empty destination")
    rows = subset_files()
    blobs = {}
    for r in rows:
        b = (Path(speech_data) / r["source_path"]).read_bytes()
        if hashlib.sha256(b).hexdigest() != r["sha256"]:
            raise ValueError(f"{r['source_path']}: checksum mismatch with the pinned subset list")
        blobs[r["source_path"]] = b
    out.mkdir(parents=True)
    utterances: Dict[tuple, Dict] = {}
    for r in rows:
        rel = Path(r["sex"]) / r["speaker"] / Path(r["source_path"]).name
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_bytes(blobs[r["source_path"]])
        key = (r["speaker"], r["sentence"])
        u = utterances.setdefault(key, {
            "id": f"human/ptdb_tug/{r['speaker']}/{r['sentence']}", "family": "human", "group": "ptdb_tug_f0",
            "role": "report_only", "speaker": r["speaker"], "sex": r["sex"], "sentence": r["sentence"],
            "text": SENTENCES[r["sentence"]], "sr": 48000, "files": {},
            "reference": {"kind": "reference_not_truth", "f0_columns": REF_COLUMNS, **REF_FRAME},
            "licence": "ODbL-1.0 (see LICENCE.txt in this folder)"})
        u["files"][r["kind"]] = {"file": rel.as_posix(), "sha256": r["sha256"], "bytes": int(r["bytes"])}
    with (out / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for u in utterances.values():
            fh.write(json.dumps(u) + "\n")
    (out / "LICENCE.txt").write_text(LICENCE_NOTE, encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(build_subset(Path(sys.argv[1]), Path(sys.argv[2])))
