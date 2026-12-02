"""Write a calibration set to disk: audio, pulse sidecars, manifest and header.

The only module that touches the filesystem. Signals and truth come from `kat_speech.catalogue`.
A set is immutable: building into an existing folder is refused, so a published set can
never be silently overwritten.

Layout under <out>/<set_id>/:
  native/<family>/<group>/sr<rate>/<stem>_32bitfloat.wav   float32, as generated
  native/<family>/<group>/sr<rate>/<stem>_16bit.wav        PCM 16-bit of the same signal
  native/<family>/<group>/sr<rate>/<stem>_pulses.csv       one row per pulse (pulse trains only)
  native/<family>/<group>/sr<rate>/<stem>_<tier>.csv       exact tier points (contour voices)
  resampled/from<S>_to<R>/<family>/<group>/<stem>_16bit.wav  ffmpeg-resampled copy (with --ffmpeg)
  manifest.jsonl          one record per signal: id, group, role, params, files, sha256, truth
  manifest_header.json    set id, time, package and library versions, counts

Paths in the manifest are relative to the set folder; no user names or absolute paths are
recorded (spec Part 1, fix 7).

Usage: py -3.11 -m kat_speech.build --out <folder> --set-id <id> [--group <group> ...] [--ffmpeg [PATH]]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import soundfile as sf
from scipy.io import wavfile

from kat_speech import __version__
from kat_speech import catalogue as c
from kat_speech import resample as rs
from kat_speech.perturbation import PulseTrain
from kat_speech import perturbation_truth as t

BIT_DEPTHS = (("32bitfloat", "FLOAT"), ("16bit", "PCM_16"))
LIBRARIES = ("numpy", "scipy", "soundfile", "praat-parselmouth", "librosa")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def location(spec: c.SignalSpec):
    """Folder (relative) and file stem for a spec id such as pert/jitter_pulses/sr16000/j0.020/s01."""
    parts = spec.id.split("/")
    return Path("native", *parts[:3]), "_".join(parts[3:]) or "signal"


def write_wav(path: Path, sig, sr: int, bits: str) -> None:
    """Write one audio file with no build-time content, so rebuilds are byte-identical.

    Float files go through scipy's writer: libsndfile adds a PEAK chunk holding a timestamp
    to float WAVs, which would make the file hash depend on when it was written. 16-bit files
    use libsndfile's float-to-PCM conversion (the convention of the earlier sets), which adds
    no PEAK chunk.
    """
    if bits == "32bitfloat":
        wavfile.write(str(path), sr, np.asarray(sig, dtype=np.float32))
    else:
        sf.write(str(path), np.asarray(sig), sr, subtype="PCM_16")


def write_sidecar(path: Path, rows: List[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_set(specs: Iterable[c.SignalSpec], out: Path, set_id: str, ffmpeg: Optional[str] = None) -> Path:
    """Write the native set; with `ffmpeg` (a path, or "" for ffmpeg on PATH), also the resampled
    companion set (kat_speech.resample)."""
    exe = rs.find_ffmpeg(ffmpeg) if ffmpeg is not None else None
    root = Path(out) / set_id
    if root.exists():
        raise FileExistsError(f"{root} exists - sets are immutable; choose a new set id")
    root.mkdir(parents=True)
    created = datetime.now(timezone.utc).isoformat()
    n_files = n_signals = n_not_built = n_resampled = 0
    resample_sources = []
    with (root / "manifest.jsonl").open("w", encoding="utf-8") as man:
        for spec in specs:
            try:
                sig, record = spec.build()
            except ValueError as exc:  # cannot be built at this rate: an expected limit
                entry = {"id": spec.id, "family": spec.family, "group": spec.group, "role": spec.role,
                         "sr": spec.sr, "params": spec.params, "status": "not_constructible",
                         "reason": f"{type(exc).__name__}: {exc}"}
                man.write(json.dumps(jsonable(entry)) + "\n")
                n_not_built += 1
                continue
            folder, stem = location(spec)
            (root / folder).mkdir(parents=True, exist_ok=True)
            files = []
            for bits, _subtype in BIT_DEPTHS:
                rel = folder / f"{stem}_{bits}.wav"
                write_wav(root / rel, sig, spec.sr, bits)
                files.append({"file": rel.as_posix(), "bits": bits, "sha256": sha256_file(root / rel)})
                n_files += 1
            entry = {
                "id": spec.id,
                "family": spec.family,
                "group": spec.group,
                "role": spec.role,
                "sr": spec.sr,
                "status": "ok",
                "params": spec.params,
                "files": files,
                "signal_dtype": str(np.asarray(sig).dtype),
                "signal_sha256": hashlib.sha256(np.ascontiguousarray(sig).tobytes()).hexdigest(),
                "truth": c.truth_for(spec, record),
            }
            if isinstance(record, dict) and "sidecar" in record:
                side = record["sidecar"]
                rel_side = folder / f"{stem}_{side['name']}.csv"
                write_sidecar(root / rel_side, side["rows"])
                entry["sidecar"] = {"file": rel_side.as_posix(), "sha256": sha256_file(root / rel_side)}
            if isinstance(record, PulseTrain):
                rel_side = folder / f"{stem}_pulses.csv"
                write_sidecar(root / rel_side, t.pulse_sidecar(record))
                entry["pulses"] = {"file": rel_side.as_posix(), "sha256": sha256_file(root / rel_side)}
            man.write(json.dumps(jsonable(entry)) + "\n")
            n_signals += 1
            if exe and spec.sr in {s for s, _ in rs.PAIRS}:
                resample_sources.append(entry)
        for src_sr, dst_sr in (rs.PAIRS if exe else ()):
            for src in resample_sources:
                if src["sr"] != src_sr:
                    continue
                native = next(f for f in src["files"] if f["bits"] == "16bit")
                rel = rs.target_path(native["file"], src_sr, dst_sr)
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                step = rs.resample_file(exe, root / native["file"], root / rel, dst_sr)
                rec = {"id": f"{src['id']}/from{src_sr}_to{dst_sr}", "set": "resampled", "source_id": src["id"],
                       "family": src["family"], "group": src["group"], "role": src["role"], "sr": dst_sr,
                       "source_sr": src_sr, "status": "ok", "source_file": native["file"],
                       "files": [{"file": rel.as_posix(), "bits": "16bit", "sha256": sha256_file(root / rel)}],
                       "chain": ["native 16-bit PCM", " ".join(step)],
                       "truth": src["truth"], "truth_refers_to": f"pre-resample signal at {src_sr} Hz"}
                note = rs.rate_note(src["truth"], dst_sr)
                if note:
                    rec["rate_note"] = note
                man.write(json.dumps(jsonable(rec)) + "\n")
                n_resampled += 1
    header = {
        "set_id": set_id,
        "created_utc": created,
        "package": {"name": "kat-speech", "version": __version__},
        "python": platform.python_version(),
        "libraries": {lib: version(lib) for lib in LIBRARIES},
        "counts": {"signals": n_signals, "audio_files": n_files + n_resampled, "not_constructible": n_not_built,
                   "resampled_files": n_resampled},
        "resampling": ({"pairs": rs.PAIRS, "template": rs.TEMPLATE, "ffmpeg": rs.ffmpeg_info(exe)} if exe else None),
        "layout": __doc__.split("Layout under <out>/<set_id>/:")[1].split("Paths in")[0].strip(),
    }
    (root / "manifest_header.json").write_text(json.dumps(header, indent=2), encoding="utf-8")
    return root


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set-id", required=True)
    ap.add_argument("--group", action="append", help="only these groups (repeatable)")
    ap.add_argument("--ffmpeg", nargs="?", const="", default=None,
                    help="also build the resampled set; optional path to ffmpeg (default: on PATH)")
    args = ap.parse_args(argv)
    specs = c.all_specs()
    if args.group:
        specs = (s for s in specs if s.group in set(args.group))
    root = write_set(specs, args.out, args.set_id, ffmpeg=args.ffmpeg)  # None: off; "": ffmpeg on PATH
    print(json.loads((root / "manifest_header.json").read_text(encoding="utf-8"))["counts"], "->", root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
