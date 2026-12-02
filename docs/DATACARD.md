# Datacard: calset, a known-answer calibration set for speech measurement tools

Working name `calset` (public name undecided). Moonscape Software, 2026. Status: built locally,
not yet published.

## What it is for

A ruler for voice and speech measurement tools: pitch trackers, jitter, shimmer and HNR
estimators, formant trackers, voice-activity detectors, spectral and timing measures. Every
synthetic file has an answer fixed by how it was built, so a tool's output can be scored
against truth rather than against another tool.

It contains no results from any tool, including MARE (the instrument it was first built to
validate). It ships signals, truth, pass rules and the code that generates them; scoring is
left to the user.

**Good uses:** checking a tool's accuracy and its failure modes (low pitch, clipping, codecs,
resampling, silence); comparing tools on one footing; regression tests for a tool's releases.

**Not for:** training or evaluating speech-deepfake detectors (the voices are deliberately
simple and would teach a detector the generator, not speech); claims about human voices from
the synthetic files alone; ranking tools by a single score without reading the per-group rules.

## Composition

All counts are generated: see `docs/TEST_TABLE.md` (one row per group) and each set's
`manifest_header.json`. Native rates: 8, 16, 22.05, 44.1 and 48 kHz. Every synthetic signal is
written twice, as 32-bit float and as 16-bit PCM holding the same values.

| Part | What | Truth |
| --- | --- | --- |
| Perturbation | Pulse trains with seeded jitter and shimmer (10 seeds per level), exact-period trains, leakage controls | Constructed; per-tool definitions for Praat, eGeMAPS and DisVoice; one row per pulse in a sidecar CSV |
| Formants | KlattGrid vowels (3 MARE targets, 12 Hillenbrand 1995 group means) and LF-source twins built without Praat | Set formant frequencies; tolerance ±60 Hz (men's range) or F0/4 |
| Pitch | Contour voices (glide, vibrato), pulse glides, steady trains | Continuous F0 formula and exact tier points; frame-dependent rules take the tool's hop |
| Creak | Steady 40-90 Hz, irregular, period-doubled | Exact pulse instants; doubled creak gives both the pulse rate and the pattern rate |
| Channel faults | Clipping at 0.1 / 1 / 5 %, DC offset, G.711 mu-law and A-law | Exact realised values on the 16-bit grid |
| Spectrum, timing, energy, coupling, room | Lifted from the earlier MARE suite with corrected truth | Exact, derived, or order across levels |
| No valid answer | Silence, -60 dBFS floor, DC only, a 20 ms voiced burst, white noise | Any numeric output for a listed measure fails |
| Invariance | Gain (-6 / -20 / -40 dB), DC shift, length (3 and 10 s) pairs | Reading must match the reference within the class tolerance |
| Resampled companions | ffmpeg (libswresample) 48 kHz down and 16 kHz up chains | The source's truth, marked as such; rate notes where formants pass the new Nyquist |
| Human tier | PTDB-TUG subset (40 utterances), VCTK speech plus silence (5 files), Hillenbrand (fetch only) | References, never truth |

## How it was made

- **Generators:** pure Python functions with explicit sample rates and fixed seeds. Two voice
  engines: Praat's KlattGrid (through Parselmouth; `calset.klattgrid`) and an LF-source model
  with Klatt cascade resonators written in NumPy (`calset.lf`, Fant 1995 read in source).
- **Reproducibility:** a build is byte-identical when rerun with the pinned library versions;
  sets are immutable once written. Kept legacy signals are proven bit-identical to the 2026-09-26
  MARE set before any truth was corrected, and every correction is a separate, recorded change.
- **Truth:** what was realised, not the nominal parameter (for example realised shimmer and
  clip rate, the exact DC level of every pulse-train file).
- **Tolerances:** `release_tolerances_v1.toml`. Published values are cited and were read in
  the source (Titze 1995, Boersma 1993, Monsen & Engebretson 1983, Kent & Vorperian 2018,
  Drugman et al. GCI review, Fant 1995); every other rule was derived and written down before
  any tool was scored. The full provenance is in `docs/PROVENANCE.md`.

## Human tier

| Source | Included | Reference | Licence |
| --- | --- | --- | --- |
| PTDB-TUG (TU Graz) | 20 speakers x TIMIT sa1, sa2: speech, laryngograph, reference pitch | RAPT on the laryngograph, 10 ms hop | ODbL 1.0 (own folder) |
| VCTK 0.92 (Edinburgh) | p226_016 mic1 plus 1 s / 3 s appended silence | The tool's own reading on the unpadded clip | CC BY 4.0 |
| Hillenbrand et al. 1995 | Not redistributed; verified fetch from the original host | Hand-checked F1-F3 | Host's permission only |

Human recordings come from their original projects, under the terms above; this set adds no
new recordings and identifies speakers only by the corpus codes.

## Known limitations

- **Praat grading Praat:** the KlattGrid vowels and the Praat jitter definition favour tools
  built on Praat. The LF twins and the per-tool truth definitions reduce this; they do not
  remove it.
- **Simple voices:** steady vowels and pulse trains, no consonants or connected synthetic speech.
  A pass shows a tool measures the property correctly in clean conditions, not in all speech.
- **Frame-dependent rules:** pitch contour, voiced frames, pauses and speech ratio need the
  tool's own hop and window to turn the rule into a number.
- **Resampled files** keep their source's truth; measuring what the resampler changed is the
  point, so they are not a second copy of the native test.
- **Human references are measurements,** with their own error (laryngograph pitch, hand-checked
  LPC formants).

## Distribution and maintenance

- **Licences:** generated audio and metadata CC BY 4.0; code MIT, except `calset.klattgrid`
  (GPL-3.0-or-later). Human folders keep their own terms. See `LICENSE`.
- **Dependencies** are declared, not bundled: NumPy, SciPy, soundfile, librosa, Parselmouth,
  ffmpeg.
- **Versioning:** a published set is never changed. Corrections produce a new set id and are
  listed in `docs/PROVENANCE.md`.
- **Contact:** Moonscape Software (moonscapesoftware.ca).
- **Cite:** Kleingertner, C. (2026). calset: a known-answer calibration set for speech
  measurement tools. Moonscape Software. (Citation to be completed with the archive DOI.)
