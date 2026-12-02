# mare-calset (working name)

Generators and documentation for a known-answer calibration set for speech measurement
tools: synthetic signals whose correct readings are fixed by construction, null and
"no valid answer" signals, and resampled controls.

**Status: pre-release, private.** Every legacy signal kept for release now comes from a
property module, proved identical to the frozen legacy generators at all five rates. The
frozen copy stays only as the reference for those tests.

## Layout

```
src/calset/_legacy/             frozen verbatim generators + catalogue (do not edit)
src/calset/perturbation.py      pulse-train voices: jitter, shimmer, exact periods
src/calset/perturbation_truth.py  truth under Praat, eGeMAPS and DisVoice definitions; pulse sidecars
src/calset/formants.py          KlattGrid vowel targets, truth and tolerances (MIT)
src/calset/klattgrid.py         Praat KlattGrid rendering, the only Parselmouth module (GPL-3.0-or-later)
src/calset/pitch.py             F0 contours, pulse glides
src/calset/timing.py, spectrum.py, energy.py, coupling.py, room.py, periodicity.py,
  formant_steps.py              legacy suite signals, moved verbatim, by property
src/calset/catalogue.py         every signal the release ships: id, group, role, params, truth
src/calset/legacy_catalogue.py  the legacy suite calls, repeated through the new modules
src/calset/build.py             writes a set: audio (float32 + 16-bit), sidecars, manifest
tests/                          contracts: legacy equivalence, truth, catalogue, build
docs/PROVENANCE.md              where every copied file came from, with hashes and checks
```

## Building a set

```
py -3.11 -m calset.build --out <folder> --set-id <id> [--group exact_period ...]
```

Sets are immutable: an existing set id is refused.

## Running the checks

```
py -3.11 -m pip install -e .[test]
py -3.11 -m pytest
```

The equivalence test needs the reference manifest; set `CALSET_V1_MANIFEST` if it is not
at the default path.

Audio is never committed. Datasets are published separately (Zenodo / Hugging Face).

## Licence

Code: MIT, except `src/calset/klattgrid.py` (GPL-3.0-or-later, because it drives Praat through
Parselmouth). Generated audio and metadata: CC BY 4.0. Human-tier folders keep their own terms
(PTDB-TUG subset ODbL 1.0; VCTK clip CC BY 4.0; Hillenbrand not redistributed). Details: `LICENSE`.
