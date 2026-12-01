# Rules of engagement for AI agents

1. `src/calset/_legacy/` is frozen. Never edit, reformat or lint-fix it. It is the
   reference that proves new code reproduces calset_2026-09-26_v1.
2. New generators go in new, property-named modules under `src/calset/` (pitch, perturbation,
   formants, timing, spectrum, channel, nulls). One property family per module.
3. Before changing what any kept signal outputs, prove the old output is reproduced
   (signal hash and truth record), commit that, then make the change as a separate commit
   with the reason recorded.
4. Generators must not import MARE or any measuring tool. They are pure functions of their
   arguments: explicit sample rate, fixed seeds, no file I/O, no globals.
5. Truth is what was constructed, not the nominal parameter. Where a tool's own definition
   differs, truth under that definition is built from the tool's source code.
6. Audio never enters git. Do not add new dependencies without the custodian's approval.
7. Custodian working files live in `_CUSTODIAN/` (gitignored).
