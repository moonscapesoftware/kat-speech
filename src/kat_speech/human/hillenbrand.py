"""Hillenbrand et al. (1995) /hVd/ vowels: a pointer and a verified fetch, not a bundle.

The release ships no Hillenbrand audio. Users fetch it from the original host at a pinned
commit; every byte is checked against the checksums in hillenbrand_files.csv (1,668 tokens:
men 540, women 576, boys 324, girls 228; 16 kHz, 16-bit). The reference formants are read
from the downloaded vowdata.dat, not redistributed here.

  python -m kat_speech.human.hillenbrand <dest>              download from GitHub, verify, extract
  python -m kat_speech.human.hillenbrand <dest> --zip FILE   use a local copy of h95-alldata.zip

Cite: Hillenbrand, Getty, Clark & Wheeler (1995), Acoustic characteristics of American English
vowels, JASA 97(5), 3099-3111. Host: github.com/santiagobarreda/hillenbrand_et_al_1995,
"hosted with permission from Jim Hillenbrand".
"""

from __future__ import annotations

import csv
import hashlib
import io
import sys
import urllib.request
import zipfile
from importlib.resources import files
from pathlib import Path
from typing import Dict, List, Optional

COMMIT = "6dd44decc8ef5b537cbb54732a3b00c8fa652e65"
SOURCE = {
    "url": f"https://github.com/santiagobarreda/hillenbrand_et_al_1995/raw/{COMMIT}/h95-alldata.zip",
    "sha256": "2560548591e3a726c88549b6dc9d226995616c26874d601c69fee8b9eee9d730",
    "bytes": 21748822,
}
GROUP_DIRS = {"men.zip": "men", "women.zip": "women", "kids.zip": "kids"}
DATA_FILES = ("vowdata.dat", "bigdata.dat", "timedata.dat", "iddata.dat", "misid.dat", "readme.txt")
POINTER = """Hillenbrand et al. (1995) vowels, fetched by kat_speech.human.hillenbrand.
Source: {url}
Not redistributed by this release. The recordings are hosted with permission from Jim
Hillenbrand; ask the authors before passing them on.
Cite: Hillenbrand, Getty, Clark & Wheeler (1995), JASA 97(5), 3099-3111.
Reference formants (vowdata.dat) are LPC-derived with hand correction: a reference, not truth.
"""


def expected_files() -> List[Dict[str, str]]:
    text = files("kat_speech.human").joinpath("hillenbrand_files.csv").read_text(encoding="utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def download(timeout: float = 120.0) -> bytes:
    with urllib.request.urlopen(SOURCE["url"], timeout=timeout) as r:
        return r.read()


def extract(archive: bytes, dest: Path) -> Path:
    """Verify the archive and every token, then write them under dest/hillenbrand_1995."""
    if len(archive) != SOURCE["bytes"] or _sha256(archive) != SOURCE["sha256"]:
        raise ValueError("h95-alldata.zip does not match the pinned checksum; refusing to extract")
    out = Path(dest) / "hillenbrand_1995"
    if out.exists():
        raise FileExistsError(f"{out} exists; choose an empty destination")
    want = {r["token"]: r for r in expected_files()}
    outer = zipfile.ZipFile(io.BytesIO(archive))
    names = outer.namelist()
    written = 0
    for inner_name, group in GROUP_DIRS.items():
        inner = zipfile.ZipFile(io.BytesIO(outer.read(next(n for n in names if n.endswith(inner_name)))))
        for member in inner.namelist():
            if not member.lower().endswith(".wav"):
                continue
            b = inner.read(member)
            token = Path(member).stem.lower()
            row = want.get(token)
            if row is None or _sha256(b) != row["sha256"]:
                raise ValueError(f"{member}: not in the checksum list or checksum mismatch")
            target = out / group / f"{token}.wav"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b)
            written += 1
    if written != len(want):
        raise ValueError(f"extracted {written} tokens, expected {len(want)}")
    for name in DATA_FILES:
        (out / name).write_bytes(outer.read(next(n for n in names if n.endswith(name))))
    (out / "POINTER.txt").write_text(POINTER.format(**SOURCE), encoding="utf-8")
    return out


def fetch(dest: Path, zip_path: Optional[Path] = None) -> Path:
    archive = Path(zip_path).read_bytes() if zip_path else download()
    return extract(archive, Path(dest))


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    zp = Path(args[args.index("--zip") + 1]) if "--zip" in args else None
    print(fetch(Path(args[0]), zp))
