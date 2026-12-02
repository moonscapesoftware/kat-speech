"""Contract: the generators never depend on the instrument they calibrate.

Allowed top-level imports only: standard library, numpy, scipy, librosa, parselmouth.
"""

import ast
import sys
from pathlib import Path

import kat_speech._legacy.generators as gen

ALLOWED_THIRD_PARTY = {"numpy", "scipy", "librosa", "parselmouth"}


def test_generators_import_nothing_from_mare():
    tree = ast.parse(Path(gen.__file__).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    unexpected = roots - stdlib - ALLOWED_THIRD_PARTY
    assert not unexpected, f"unexpected imports: {sorted(unexpected)}"
