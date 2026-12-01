# Provenance

## Frozen legacy generators

`src/calset/_legacy/generators.py` is a byte-for-byte copy, made 2026-12-01, of:

| | |
| --- | --- |
| Source repo | moonscapesoftware/mare-pipeline (private) |
| Source path | tools/calibration/generators.py |
| Last commit touching the file | 4d033ba560ea68b842fac10b3de339cea02b7c52 (2026-10-29) |
| mare-pipeline HEAD at copy time | e23ff33443e96896ff9ca0fec60f9d50cb98dc81 |
| SHA-256 (source and copy) | 347d365017766d65dfa580d2296e0993f0440d82b6b4ce92eaad8e31717e5daa |

`src/calset/_legacy/catalogue.py` copies `signals_at` and `jsonable` from
`tools/calibration/build_asset_sets.py` with only the import changed.

## Reference set

`calset_2026-09-26_v1` (built 2026-09-27 by build_asset_sets.py; 1,266 files, 80 signals,
8 / 16 / 22.05 / 44.1 / 48 kHz native plus ffmpeg-resampled copies). Its manifest is the
equivalence target in `tests/test_legacy_equivalence.py`.

## Release design

Spec, Part 1 (coverage) and Part 2 (truth and tolerances): Claude docs, plain-text copies
in the MoonScape Software project under `claude/calset_release/`.

## Open items

- Code licence not chosen. Parselmouth is GPL-licensed; the KlattGrid generator imports it.
  Candidate: keep Parselmouth-dependent generators in their own module and decide its
  licence separately. Audio licence planned as CC BY 4.0 or CC0.
- Public name undecided; `calset` is a working name.
