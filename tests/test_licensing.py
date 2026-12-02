"""Licence boundaries hold in the code: one GPL module, everything else runs without Praat."""

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "kat_speech"


def _imports(path: Path) -> set:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            names.add(n.module.split(".")[0])
    return names


def test_only_klattgrid_touches_parselmouth():
    users = {p.relative_to(SRC).as_posix() for p in SRC.rglob("*.py")
             if "_legacy" not in p.parts and "parselmouth" in _imports(p)}
    assert users == {"klattgrid.py"}


def test_klattgrid_carries_its_gpl_header_and_the_rest_do_not():
    assert "SPDX-License-Identifier: GPL-3.0-or-later" in (SRC / "klattgrid.py").read_text(encoding="utf-8")
    for p in SRC.rglob("*.py"):
        if p.name != "klattgrid.py" and "_legacy" not in p.parts:
            assert "GPL-3.0" not in p.read_text(encoding="utf-8").split('"""')[0], p


def test_licence_files_present():
    assert "MIT License" in (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Version 3, 29 June 2007" in (ROOT / "LICENSES" / "GPL-3.0-or-later.txt").read_text(encoding="utf-8")
    assert "Attribution 4.0 International" in (ROOT / "LICENSES" / "CC-BY-4.0.txt").read_text(encoding="utf-8")


def test_non_praat_groups_build_with_parselmouth_blocked(monkeypatch):
    monkeypatch.setitem(sys.modules, "parselmouth", None)
    monkeypatch.setitem(sys.modules, "parselmouth.praat", None)
    from kat_speech import catalogue as c
    for s in c.all_specs():
        if s.group in ("jitter_pulses", "lf_formants", "creak_steady", "no_valid_answer") and s.sr == 16000:
            sig, _ = s.build()
            assert len(sig) > 0
    klatt = next(s for s in c.all_specs() if s.group == "formants_legacy")
    with pytest.raises(ImportError):
        klatt.build()


def test_klattgrid_names_the_extra_when_parselmouth_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "parselmouth", None)
    monkeypatch.setitem(sys.modules, "parselmouth.praat", None)
    from kat_speech import catalogue as c
    klatt = next(s for s in c.all_specs() if s.group == "formants_legacy")
    with pytest.raises(ImportError, match=r"kat-speech\[praat\]"):
        klatt.build()


def test_parselmouth_is_an_optional_extra_not_a_default_dependency():
    import tomllib
    proj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert not any(d.startswith("praat-parselmouth") for d in proj["dependencies"])
    assert any(d.startswith("praat-parselmouth") for d in proj["optional-dependencies"]["praat"])
