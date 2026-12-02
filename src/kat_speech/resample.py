"""Resampled companion set: the same signals after a real resampler, as in calset_2026-09-26_v1.

Two chains, from the native 16-bit files:
  down  48 kHz -> 8, 16, 22.05, 44.1 kHz   (a 48 kHz studio master delivered at a lower rate)
  up    16 kHz -> 44.1, 48 kHz             (a 16 kHz recording delivered at a higher rate)

The resampler is ffmpeg's libswresample with its defaults, the one the PACC-T codec study and
the v1 set used, with three additions so files are byte-reproducible for a given ffmpeg build:
bit-exact flags, no metadata, explicit 16-bit PCM. The sample data match v1's template
(ffmpeg -y -i IN -ar R -ac 1 OUT); only the WAV header metadata differs.

Truth of a resampled file is the truth of its pre-resample source, marked as such
("truth_refers_to"). Measuring what the resampler changes is the point of this set; where the
target rate cannot carry what the truth describes (a formant above the new Nyquist, an alias
band), the record says so and the native file at that rate is the valid test.

ffmpeg is a user-installed requirement, like Parselmouth; it is not imported or bundled.
"""

from __future__ import annotations

import shutil
import subprocess  # nosec B404 - runs the user's own ffmpeg on local files only
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Tuple

DOWN_SOURCE, DOWN_TARGETS = 48000, (8000, 16000, 22050, 44100)
UP_SOURCE, UP_TARGETS = 16000, (44100, 48000)
PAIRS: Tuple[Tuple[int, int], ...] = tuple((DOWN_SOURCE, r) for r in DOWN_TARGETS) + tuple(
    (UP_SOURCE, r) for r in UP_TARGETS)
TEMPLATE = ["-nostdin", "-y", "-i", "{in}", "-ar", "{sr}", "-ac", "1", "-c:a", "pcm_s16le",
            "-fflags", "+bitexact", "-flags:a", "+bitexact", "-map_metadata", "-1", "{out}"]


def find_ffmpeg(path: Optional[str] = None) -> str:
    exe = path or shutil.which("ffmpeg")
    if not exe:
        raise FileNotFoundError("ffmpeg not found; install it or pass its path (the resampled set needs it)")
    return exe


def ffmpeg_info(exe: str) -> Dict[str, str]:
    out = subprocess.run([exe, "-hide_banner", "-version"], capture_output=True, text=True, check=True).stdout
    lines = out.splitlines()
    return {"version": lines[0] if lines else "?",
            "libswresample": next((ln.strip() for ln in lines if ln.startswith("libswresample")), "?")}


def resample_file(exe: str, src: Path, dst: Path, sr: int) -> List[str]:
    args = [a.format(**{"in": str(src), "out": str(dst), "sr": sr}) for a in TEMPLATE]
    subprocess.run([exe, "-hide_banner", "-loglevel", "error", *args], check=True)
    return ["ffmpeg", *[a.replace(str(src), "IN").replace(str(dst), "OUT") for a in args]]


def target_path(native_rel: str, src_sr: int, dst_sr: int) -> PurePosixPath:
    """native/<family>/<group>/sr<S>/<stem>_16bit.wav -> resampled/from<S>_to<R>/<family>/<group>/<stem>_16bit.wav"""
    p = PurePosixPath(native_rel)
    family_group = p.parts[1:-2]
    return PurePosixPath("resampled", f"from{src_sr}_to{dst_sr}", *family_group, p.name)


def rate_note(truth: Dict, dst_sr: int) -> Optional[str]:
    """Flag truth the target rate cannot carry; None when nothing is flagged."""
    nyq = dst_sr / 2
    over = [k for k in ("F1_hz", "F2_hz", "F3_hz", "F4_hz") if isinstance(truth.get(k), (int, float))
            and truth[k] >= 0.9 * nyq]
    if over:
        return f"{', '.join(over)} at or above 90% of the new Nyquist ({nyq:g} Hz); use the native file at this rate"
    return None
