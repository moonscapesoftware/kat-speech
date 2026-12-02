"""Real speech plus appended silence: the only valid speech-ratio known answer.

One VCTK utterance (p226_016, microphone 1), unchanged, plus four padded versions: 1 s and
3 s of appended silence, each as digital zeros or as a -60 dBFS white-noise floor (seeded).
Appended silence is not speech, so a tool whose speech ratio on the original is r0 should
read, on a clip padded by P seconds,

    r_padded = r0 * T / (T + P)          (T = original length)

r0 is the tool's own reading on the unpadded clip; the test checks consistency, not an
absolute ratio (real speech has no construction truth for where speech starts and stops).
Tolerance (derived, release register): one analysis hop of the tool at the padding edge,
hop / (T + P). A synthetic vowel/silence pattern cannot stand in for this test: validation
dictionary 4.52 found a neural VAD calling most synthetic gaps speech but 0 % of silence
appended to real speech.

Source: CSTR VCTK Corpus 0.92 (Yamagishi, Veaux & MacDonald, University of Edinburgh),
CC BY 4.0. Input: wav48_silence_trimmed/p226/p226_016_mic1.flac from VCTK-Corpus-0.92.zip,
SHA-256 pinned below (the clip MARE's suite used; verified byte-identical to the corpus file on
2026-12-01). Changes: silence appended; nothing else.

  python -m kat_speech.human.vctk <p226_016_mic1.flac> <dest>
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

from kat_speech.build import write_wav

SOURCE = {
    "utterance": "p226_016", "microphone": "mic1", "corpus": "CSTR VCTK Corpus 0.92",
    "member": "wav48_silence_trimmed/p226/p226_016_mic1.flac",
    "text": "The Norsemen considered the rainbow as a bridge over which the gods passed from earth to their home in the sky.",
    "sha256": "4b3124fbf362cff6f20e557cf18d20f2975f8f76d42a2942612ce67921b408da",
    "sr": 48000, "frames": 394112,
}
PAD_SECONDS = (1.0, 3.0)
PAD_KINDS = ("zeros", "floor_m60dbfs")
FLOOR_RMS = 10 ** (-60 / 20)
LICENCE_NOTE = """Speech: CSTR VCTK Corpus 0.92, Christophe Veaux, Junichi Yamagishi and Kirsten MacDonald,
University of Edinburgh, Centre for Speech Technology Research. doi:10.7488/ds/2645
Licensed under Creative Commons Attribution 4.0 International:
http://creativecommons.org/licenses/by/4.0/legalcode

Changes: utterance p226_016 (microphone 1) unchanged in *_orig; the other files append 1 s or
3 s of silence (digital zeros, or seeded white noise at -60 dBFS RMS) to the end. No other
processing. Keep this attribution with any copy.
"""


def padded(y: np.ndarray, sr: int, pad_s: float, kind: str) -> np.ndarray:
    n = int(round(pad_s * sr))
    if kind == "zeros":
        tail = np.zeros(n)
    elif kind == "floor_m60dbfs":
        tail = np.random.default_rng(int(pad_s)).normal(0.0, FLOOR_RMS, n)
    else:
        raise ValueError(kind)
    return np.concatenate([np.asarray(y, np.float64), tail])


def variants(y: np.ndarray, sr: int) -> List[Tuple[str, np.ndarray, Dict]]:
    t = len(y) / sr
    out = [("orig", np.asarray(y, np.float64), {"pad_s": 0.0, "pad_kind": None,
                                                "speech_ratio": "r0 (the tool's own reading; the reference)"})]
    for p in PAD_SECONDS:
        for k in PAD_KINDS:
            out.append((f"pad{int(p)}s_{k}", padded(y, sr, p, k), {
                "pad_s": p, "pad_kind": k, "length_s": t + p,
                "speech_ratio": f"r0 * {t:.6f} / {t + p:.6f}",
                "speech_ratio_factor": t / (t + p),
                "tolerance": {"speech_ratio": f"hop_s / {t + p:.6f}",
                              "basis": "derivation: one analysis hop of the tool at the padding edge"}}))
    return out


def build(source_flac: Path, dest: Path) -> Path:
    b = Path(source_flac).read_bytes()
    if hashlib.sha256(b).hexdigest() != SOURCE["sha256"]:
        raise ValueError("source clip does not match the pinned SHA-256")
    y, sr = sf.read(str(source_flac), dtype="float64")
    if sr != SOURCE["sr"] or len(y) != SOURCE["frames"] or y.ndim != 1:
        raise ValueError("source clip has unexpected rate, length or channels")
    out = Path(dest) / "vctk_speech_plus_silence"
    if out.exists():
        raise FileExistsError(f"{out} exists; choose an empty destination")
    out.mkdir(parents=True)
    t = len(y) / sr
    with (out / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for name, sig, truth in variants(y, sr):
            fname = f"p226_016_mic1_{name}.wav"
            write_wav(out / fname, sig, sr, "32bitfloat")  # no PEAK timestamp: rebuilds are byte-identical
            rec = {"id": f"human/vctk_speech_ratio/{name}", "family": "human", "group": "speech_ratio_real",
                   "role": "scored" if name != "orig" else "reference", "sr": sr, "file": fname,
                   "sha256": hashlib.sha256((out / fname).read_bytes()).hexdigest(),
                   "source": SOURCE, "original_length_s": t, "truth": truth,
                   "licence": "CC BY 4.0 (see LICENCE.txt in this folder)"}
            fh.write(json.dumps(rec) + "\n")
    (out / "LICENCE.txt").write_text(LICENCE_NOTE, encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(build(Path(sys.argv[1]), Path(sys.argv[2])))
