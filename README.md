# mare-calset (working name)

Generators and documentation for a known-answer calibration set for speech measurement
tools: synthetic signals whose correct readings are fixed by construction, null and
"no valid answer" signals, and resampled controls.

**Status: pre-release, private.** This repository currently holds a frozen copy of the
MARE calibration generators and the test that proves it reproduces the existing set
exactly. Cleanup into property-named modules comes next, signal by signal, under that test.

## Layout

```
src/calset/_legacy/   frozen verbatim generators + catalogue (do not edit)
tests/                contracts: legacy equivalence, no dependency on MARE
docs/PROVENANCE.md    where every copied file came from, with hashes
```

## Running the checks

```
py -3.11 -m pip install -e .[test]
py -3.11 -m pytest
```

The equivalence test needs the reference manifest; set `CALSET_V1_MANIFEST` if it is not
at the default path.

Audio is never committed. Datasets are published separately (Zenodo / Hugging Face).
