"""Enumerate every native signal of calset_2026-09-26_v1, as build_asset_sets.py did.

Copied from mare-pipeline tools/calibration/build_asset_sets.py (signals_at, jsonable),
with the module import changed to this package. Logic unchanged.
"""

from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np

from kat_speech._legacy import generators as g

RATES = (8000, 16000, 22050, 44100, 48000)


def jsonable(x):
    """Convert numpy scalars and non-finite floats exactly as the original manifest writer did."""
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def signals_at(sr: int) -> Iterator[Tuple[str, str, object, dict]]:
    """Everything the set holds at one rate: (family, stem, signal_or_None, truth)."""
    for stem in g.LEGACY_SPECS:
        sig, truth = g.build(stem, sr)
        yield "legacy", stem, sig, truth
    for name in g.KLATT_VOWELS:
        sig, truth = g.make_klatt_vowel(name, sr)
        yield "klatt", f"klatt_{name}", sig, truth
    for test, label, sig, truth in g.suite_signals(sr):
        if not truth["rate_dependent"]:
            continue  # pure statistics, not audio
        yield "suite", f"t{test:02d}_{label}", sig, truth
