# mare-calset (working name)

Generators and documentation for a known-answer calibration set for speech measurement
tools: synthetic signals whose correct readings are fixed by construction, null and
"no valid answer" signals, and resampled controls.

**Status: pre-release, private.** The perturbation family (jitter, shimmer, exact-period
F0, leakage) is cleaned up and buildable; other families are still served by the frozen
legacy generators while they are cleaned up, signal by signal, under the equivalence tests.

## Layout

```
src/calset/_legacy/             frozen verbatim generators + catalogue (do not edit)
src/calset/perturbation.py      pulse-train voices: jitter, shimmer, exact periods
src/calset/perturbation_truth.py  truth under Praat, eGeMAPS and DisVoice definitions; pulse sidecars
src/calset/catalogue.py         every signal the release ships: id, group, role, params, truth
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
