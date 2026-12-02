"""Contract: the frozen legacy generators reproduce calset_2026-09-26_v1 exactly.

Every native signal's construction record (truth, including signal_sha256) must match the
published manifest at all five rates. This is the gate every later cleanup must keep passing
for the signals it keeps.

Set CALSET_V1_MANIFEST to the manifest.jsonl path if it is not at the default location.
"""

import json
import os
from pathlib import Path

import pytest

from kat_speech._legacy.catalogue import RATES, jsonable, signals_at

DEFAULT = Path(
    r"C:\Alexandria\training\Datasets\mare_calibration_sets\calset_2026-09-26_v1\manifest.jsonl"
)
MANIFEST = Path(os.environ.get("CALSET_V1_MANIFEST", str(DEFAULT)))

pytestmark = pytest.mark.skipif(not MANIFEST.exists(), reason=f"manifest not found: {MANIFEST}")


def _published(sr):
    """Every native record at this rate, as (stem, bits, truth). Each signal has one record per
    bit depth (or one not_constructible record), and every one of them is checked."""
    out = []
    with MANIFEST.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["set"] == "native" and r["sr"] == sr:
                out.append((r["stem"], r.get("bits"), r["truth"]))
    return out


def _canon(d):
    return json.dumps(d, sort_keys=True)


@pytest.mark.parametrize("sr", RATES)
def test_native_signals_match_published_manifest(sr):
    published = _published(sr)
    regenerated = {stem: jsonable(truth) for _, stem, _, truth in signals_at(sr)}
    assert {s for s, _, _ in published} == set(regenerated), "signal list changed"
    differing = sorted(
        f"{s} ({bits or 'not_constructible'})"
        for s, bits, truth in published
        if _canon(truth) != _canon(regenerated[s])
    )
    assert not differing, f"{len(differing)} records differ at {sr} Hz: {differing[:10]}"
