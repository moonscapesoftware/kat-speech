"""Real speech with known gaps: exact silences cut into VCTK utterances.

Four speakers read the same rainbow-passage sentence (VCTK utterance 016, microphone 1):
p225 (F), p226 (M), p227 (M), p228 (F). Each source clip is kept unchanged as a reference,
then rebuilt four ways:

  gaps_real             gaps of 0.2, 0.3, 0.5 and 1.0 s cut into ongoing speech     scored
  gaps_real_short       gaps of 0.05, 0.08, 0.1 and 0.15 s at the same points        report only
  gaps_real_background  the 0.2-1.0 s clip (zero fill) with white noise over the
                        whole clip at 40, 30, 26, 20 and 12 dB below its loudest
                        10 ms frame                                                  report only
  lead_silence_real     0.5 s and 1.0 s of digital zeros before the speech          scored

Gaps are filled two ways: digital zeros, or seeded white noise at -60 dBFS RMS (the floor used
by kat_speech.human.vctk). Short gaps are report-only because detectors bridge silences under
about 0.2 s on purpose: stop closures in real speech are that short (Heldner and Edlund 2010
bridge silences under 180 ms for that reason and cite a detection threshold near 200 ms;
El Hajal and Magimai-Doss 2026 score pauses of 0.2 s or more). A miss there is a setting.

Insertion rule (construction, no detector): candidate cut times on a 10 ms grid, at least 0.4 s
from either end of the clip, where every 10 ms frame in the 100 ms on each side is within 20 dB
of the clip's 95th-percentile frame level. The cut therefore lands inside ongoing speech and
both edges of the gap are sharp. Four points are drawn from the candidates with a fixed seed,
at least 1.0 s apart; gap lengths are assigned to points by a seeded permutation. The short and
long sets use the same points, so they differ only in gap length.

Truth is exact to the sample: each gap's start and end in the output timeline. Natural pauses
already in the speech are not judged. The background level is measured on the zero-filled clip
and stored with the noise RMS.

Source: CSTR VCTK Corpus 0.92 (Yamagishi, Veaux and MacDonald, University of Edinburgh),
CC BY 4.0, wav48_silence_trimmed/<speaker>/<speaker>_016_mic1.flac, SHA-256 pinned below.

  python -m kat_speech.human.vctk_gaps <folder holding the four flac files> <dest>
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

SPEAKERS = {"p225": "F", "p226": "M", "p227": "M", "p228": "F"}
UTTERANCE = "016"
TEXT = "The Norsemen considered the rainbow as a bridge over which the gods passed from earth to their home in the sky."
SHA256 = {  # wav48_silence_trimmed/<spk>/<spk>_016_mic1.flac in VCTK-Corpus-0.92.zip, read 2026-12-14
    "p225": "1da4054fe912f09319bff9318a5c19895d3c9a72c05aae190b2c9c33ab856497",
    "p226": "4b3124fbf362cff6f20e557cf18d20f2975f8f76d42a2942612ce67921b408da",  # = kat_speech.human.vctk
    "p227": "9b65dba100381205362371e827907253e141e12e8e85733c23269d7a2e3b1391",
    "p228": "546fef80b00eef58b8f7a0e2fe7ad029d33a6ad2c336c412672a9e826494126a",
}
FRAMES = {"p225": 323272, "p226": 394112, "p227": 376990, "p228": 383925}

LONG_S = (0.2, 0.3, 0.5, 1.0)
SHORT_S = (0.05, 0.08, 0.1, 0.15)
BACKGROUND_DB = (40.0, 30.0, 26.0, 20.0, 12.0)
LEAD_S = (0.5, 1.0)
FILLS = ("zeros", "floor_m60dbfs")
FLOOR_RMS = 10 ** (-60 / 20)

HOP_S = 0.010
EDGE_S = 0.4
SEPARATION_S = 1.0
GUARD_S = 0.1
NEAR_DB = 20.0
N_GAPS = 4
SEED = 20261214

LICENCE_NOTE = """Speech: CSTR VCTK Corpus 0.92, Christophe Veaux, Junichi Yamagishi and Kirsten MacDonald,
University of Edinburgh, Centre for Speech Technology Research. doi:10.7488/ds/2645
Licensed under Creative Commons Attribution 4.0 International:
http://creativecommons.org/licenses/by/4.0/legalcode

Changes: utterance 016 (microphone 1) of speakers p225, p226, p227 and p228, unchanged in *_orig.
The other files cut silences of known length into the speech (digital zeros or seeded white noise
at -60 dBFS RMS), add seeded white noise over the whole clip at a stated level, or put digital
zeros before the speech. Every change and its exact timing is listed in manifest.jsonl.
Keep this attribution with any copy.
"""


def source_name(spk: str) -> str:
    return f"{spk}_{UTTERANCE}_mic1.flac"


def frame_db(y: np.ndarray, sr: int, hop_s: float = HOP_S) -> np.ndarray:
    """RMS level of consecutive, non-overlapping frames, in dB re full scale."""
    n = int(round(hop_s * sr))
    k = len(y) // n
    rms = np.sqrt(np.mean(np.asarray(y[: k * n], np.float64).reshape(k, n) ** 2, axis=1))
    return 20 * np.log10(rms + 1e-12)


def candidates(y: np.ndarray, sr: int) -> List[int]:
    """Frame indices i (cut at i * hop) with ongoing speech on both sides."""
    db = frame_db(y, sr)
    ok = db >= np.percentile(db, 95) - NEAR_DB
    g = int(round(GUARD_S / HOP_S))
    lo, hi = int(round(EDGE_S / HOP_S)), len(db) - int(round(EDGE_S / HOP_S))
    return [i for i in range(max(lo, g), min(hi, len(db) - g) + 1) if ok[i - g: i + g].all()]


def insertion_points(y: np.ndarray, sr: int, n: int = N_GAPS, seed: int = SEED) -> List[float]:
    """n cut times (s), at least SEPARATION_S apart; ValueError if the clip has too few."""
    cand = candidates(y, sr)
    rng = np.random.default_rng(seed)
    picked: List[int] = []
    sep = int(round(SEPARATION_S / HOP_S))
    for i in rng.permutation(cand):
        if all(abs(int(i) - p) >= sep for p in picked):
            picked.append(int(i))
        if len(picked) == n:
            return [round(p * HOP_S, 6) for p in sorted(picked)]
    raise ValueError(f"only {len(picked)} insertion points found, {n} needed")


def gap_fill(n: int, kind: str, seed: int) -> np.ndarray:
    if kind == "zeros":
        return np.zeros(n)
    if kind == "floor_m60dbfs":
        return np.random.default_rng(seed).normal(0.0, FLOOR_RMS, n)
    raise ValueError(kind)


def with_gaps(y: np.ndarray, sr: int, points: List[float], durs: List[float], kind: str,
              seed: int = SEED) -> Tuple[np.ndarray, List[Dict]]:
    """Cut a gap of durs[k] at points[k]; truth (s) is in the new timeline."""
    out, truth, cursor, added = [], [], 0, 0
    for k, (t, d) in enumerate(zip(points, durs)):
        i, n = int(round(t * sr)), int(round(d * sr))
        out += [np.asarray(y[cursor:i], np.float64), gap_fill(n, kind, seed + k)]
        start = i + added
        truth.append({"start_s": start / sr, "end_s": (start + n) / sr, "dur_s": n / sr,
                      "cut_in_source_s": i / sr})
        added += n
        cursor = i
    out.append(np.asarray(y[cursor:], np.float64))
    return np.concatenate(out), truth


def with_background(y: np.ndarray, sr: int, below_peak_db: float, seed: int) -> Tuple[np.ndarray, Dict]:
    """White noise over the whole clip, RMS = loudest 10 ms frame RMS minus below_peak_db."""
    peak_db = float(frame_db(y, sr).max())
    rms = 10 ** ((peak_db - below_peak_db) / 20)
    sig = y + np.random.default_rng(seed).normal(0.0, rms, len(y))
    gain = 1.0
    if np.max(np.abs(sig)) > 0.99:  # keep every sample in range; the ratio is unchanged
        gain = 0.99 / float(np.max(np.abs(sig)))
        sig = sig * gain
    return sig, {"below_peak_db": below_peak_db, "peak_frame_db": peak_db,
                 "noise_rms": rms * gain, "gain_applied": gain}


def with_lead(y: np.ndarray, sr: int, lead_s: float) -> np.ndarray:
    return np.concatenate([np.zeros(int(round(lead_s * sr))), np.asarray(y, np.float64)])


def variants(spk: str, y: np.ndarray, sr: int) -> List[Tuple[str, str, str, np.ndarray, Dict]]:
    """(name, group, role, signal, truth) for one speaker."""
    seed = SEED + int(spk[1:])
    points = insertion_points(y, sr, seed=seed)
    order = list(np.random.default_rng(seed).permutation(N_GAPS))
    long_d = [LONG_S[j] for j in order]
    short_d = [SHORT_S[j] for j in order]
    t0 = len(y) / sr
    out = [("orig", "lead_silence_real", "reference", np.asarray(y, np.float64),
            {"lead_s": "l0 (the tool's own reading; the reference)", "points_s": points})]
    for kind in FILLS:
        sig, truth = with_gaps(y, sr, points, long_d, kind, seed)
        out.append((f"gaps_{kind}", "gaps_real", "scored", sig, {"fill": kind, "gaps": truth}))
        sig, truth = with_gaps(y, sr, points, short_d, kind, seed)
        out.append((f"gaps_short_{kind}", "gaps_real_short", "report_only", sig, {"fill": kind, "gaps": truth}))
    base, truth = with_gaps(y, sr, points, long_d, "zeros", seed)
    for k, lvl in enumerate(BACKGROUND_DB):
        sig, bg = with_background(base, sr, lvl, seed + 100 + k)
        out.append((f"gaps_bg{int(lvl)}db", "gaps_real_background", "report_only", sig,
                    {"fill": "zeros", "gaps": truth, "background": bg}))
    for lead in LEAD_S:
        out.append((f"lead{lead:g}s", "lead_silence_real", "scored", with_lead(y, sr, lead),
                    {"lead_added_s": lead, "lead_s": f"l0 + {lead:g}", "original_length_s": t0}))
    return out


def build(src_dir: Path, dest: Path) -> Path:
    out = Path(dest) / "vctk_gaps"
    if out.exists():
        raise FileExistsError(f"{out} exists; choose an empty destination")
    clips = {}
    for spk in SPEAKERS:
        p = Path(src_dir) / source_name(spk)
        b = p.read_bytes()
        if hashlib.sha256(b).hexdigest() != SHA256[spk]:
            raise ValueError(f"{p.name} does not match the pinned SHA-256")
        y, sr = sf.read(str(p), dtype="float64")
        if sr != 48000 or y.ndim != 1 or len(y) != FRAMES[spk]:
            raise ValueError(f"{p.name} has unexpected rate, length or channels")
        clips[spk] = (y, sr, hashlib.sha256(b).hexdigest())
    out.mkdir(parents=True)
    with (out / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for spk, (y, sr, sha) in clips.items():
            (out / spk).mkdir()
            for name, group, role, sig, truth in variants(spk, y, sr):
                fname = f"{spk}/{spk}_{UTTERANCE}_mic1_{name}.wav"
                write_wav(out / fname, sig, sr, "32bitfloat")  # no PEAK timestamp: rebuilds are byte-identical
                rec = {"id": f"human/vctk_gaps/{spk}/{name}", "family": "human", "group": group, "role": role,
                       "sr": sr, "file": fname, "sha256": hashlib.sha256((out / fname).read_bytes()).hexdigest(),
                       "source": {"corpus": "CSTR VCTK Corpus 0.92", "speaker": spk, "sex": SPEAKERS[spk],
                                  "member": f"wav48_silence_trimmed/{spk}/{source_name(spk)}", "sha256": sha,
                                  "text": TEXT},
                       "truth": truth, "licence": "CC BY 4.0 (see LICENCE.txt in this folder)"}
                fh.write(json.dumps(rec) + "\n")
    (out / "LICENCE.txt").write_text(LICENCE_NOTE, encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(build(Path(sys.argv[1]), Path(sys.argv[2])))
