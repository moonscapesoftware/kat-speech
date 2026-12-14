# Rules of engagement for AI agents

1. `src/kat_speech/_legacy/` is frozen. Never edit, reformat or lint-fix it. It is the
   reference that proves new code reproduces calset_2026-09-26_v1.
2. New generators go in new, property-named modules under `src/kat_speech/` (pitch, perturbation,
   formants, timing, spectrum, channel, nulls, level, spectral_tilt, ...). One property family
   per module. A new group needs: catalogue entries, a register entry if it is judged, tests,
   the regenerated test table (`python -m kat_speech.test_table`), and a PROVENANCE entry.
3. Before changing what any kept signal outputs, prove the old output is reproduced
   (signal hash and truth record), commit that, then make the change as a separate commit
   with the reason recorded.
4. Generators must not import MARE or any measuring tool. They are pure functions of their
   arguments: explicit sample rate, fixed seeds, no file I/O, no globals.
5. Truth is what was constructed, not the nominal parameter. Where a tool's own definition
   differs, truth under that definition is built from the tool's source code.
6. Audio never enters git. Do not add new dependencies without the custodian's approval.
7. Custodian working files live in `_CUSTODIAN/` (gitignored).
8. Licence boundary: only `src/kat_speech/klattgrid.py` (GPL-3.0-or-later) may import Parselmouth or
   call Praat. Every other module is MIT and must import klattgrid lazily, inside the function
   that renders, so it runs with Parselmouth absent. tests/test_licensing.py enforces this.
9. Human recordings are references, never truth; only silence added to them by construction
   (appended, inserted or put in front) carries truth. They are never committed; only checksum
   lists and pinned SHA-256 values are. Each human folder carries its own licence file;
   Hillenbrand audio (which includes children) is never redistributed; any other human audio
   shipped is adult speech only.
