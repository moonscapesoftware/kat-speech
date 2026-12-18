# Datacard: KAT-Speech: Known-Answer Tests for Speech Feature Measurement

Python package `kat-speech` (import `kat_speech`). Moonscape Software, 2026. Status: built locally,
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

**Size (release candidate rc3, 2026-12-14):** 7,799 WAV files and 1,041 MB uncompressed (decimal MB).

| Part | Files | Audio | Size |
| --- | --- | --- | --- |
| Native synthetic set (2,393 signals, each as float and 16-bit; with pulse and tier sidecars) | 4,786 | 2.0 h (1.0 h per format) | 620 MB |
| Resampled companions (16-bit) | 2,880 | 1.2 h | 264 MB |
| Human tier (PTDB-TUG subset, VCTK clips) | 133 WAV + reference files | 18 min | 152 MB |
| Manifest and header | 2 | | 6 MB |

Exact counts for any build are in its `manifest_header.json`; per-group counts and pass rules
are in `docs/TEST_TABLE.md`. Native rates: 8, 16, 22.05, 44.1 and 48 kHz.

**Two formats per signal.** The float file is the generator's output. The 16-bit file is
written from it by libsndfile 1.2.2 (bundled with soundfile 0.13.1), which truncates: float x
becomes floor(x × 32768), clipped to [-32768, 32767], with no dither (measured 2026-12-02). In
range the two files differ by at most one 16-bit step (about -90 dBFS), with an average
offset of half a step. Truth is computed from the generator, so it holds for both within that
quantisation. The clipping and G.711 signals are built on the 16-bit grid, so their two files
hold identical values.

**Levels:** apart from the clipping test signals, which are clipped on purpose at the 16-bit
maximum, every float signal peaks below full scale, so no 16-bit copy clips by accident (checked
by a test over the whole catalogue). Six legacy signals that reached full scale were rescaled on
2026-12-02, level only: three noise signals to peak 0.7 and two tones and a pulse train to 0.99.
Each one's truth record gives the gain applied.

| Part | What | Truth |
| --- | --- | --- |
| Perturbation | Pulse trains with seeded jitter and shimmer (10 seeds per level), exact-period trains, leakage controls | Constructed; per-tool definitions for Praat, eGeMAPS and DisVoice; one row per pulse in a sidecar CSV |
| Formants | KlattGrid vowels: three reference vowels at F0 120 Hz (schwa-like F1/F2/F3 500/1500/2500 Hz, open-like 700/1220/2600, close-like 300/2200/2900) and the 12 Hillenbrand et al. (1995) vowel means for men, women and children; LF-source versions of all 15, built without Praat (from v1.0.1 with the same formants above F4 as the KlattGrid vowels; known issue LF-01) | Set formant frequencies; tolerance ±60 Hz (men's range) or F0/4 |
| Pitch | Contour voices (glide, vibrato), pulse glides, steady trains | Continuous F0 formula and exact tier points; frame-dependent rules take the tool's hop |
| Creak | Steady 40-90 Hz, irregular, period-doubled | Exact pulse instants; doubled creak gives both the pulse rate and the pattern rate |
| Channel faults | Clipping at 0.1 / 1 / 5 %, DC offset, G.711 mu-law and A-law | Exact realised values on the 16-bit grid |
| Spectrum, timing, energy, coupling, room | High-frequency power share, alias share, spectral entropy, band-limited noise, pause timing, rhythm (nPVI), breath in pauses, Teager energy, noise-floor consistency, phase coupling, group delay, glottal-to-noise excitation, room decay tails, CPPS noise series | Exact, derived, or order across levels |
| No valid answer | Silence, -60 dBFS floor, DC only, a 20 ms voiced burst, white noise | Any number for a listed measure fails, 0.0 included; NaN, null / None, an omitted field or an explicit undefined flag passes |
| Invariance | Gain (-6 / -20 / -40 dB), DC shift, length (3 and 10 s) pairs | Reading must match the reference within the class tolerance |
| High voices | Exact-period pulses, jitter and shimmer trains and KlattGrid vowels (Hillenbrand children's formants) at F0 300, 400 and 500 Hz | Same truth and tolerances as the 120 Hz groups; formants F0 / 4 |
| Noise ladder | The exact-period, schwa, 2 % jitter and 2 % shimmer voices with white noise at 30, 20 and 10 dB SNR | Reported drift from the clean reading; no pass mark |
| Spectral tilt | Harmonic complexes (F0 110 Hz, to 5 kHz) whose harmonic levels fall by exactly 0, 3, 6, 9 or 12 dB per octave | Alpha ratio, Hammarberg index and spectral slopes computed from the components; judged on order |
| Level steps | The schwa vowel at five levels, each exactly half the amplitude of the one before (-16 to -40 dBFS RMS) | Power-based level: 6.0206 dB per step within 0.01 dB; compressive loudness: order |
| Resampled companions | ffmpeg (libswresample) 48 kHz down and 16 kHz up chains | The source's truth, marked as such; rate notes where formants pass the new Nyquist |
| Human tier | PTDB-TUG subset (40 utterances), VCTK speech plus silence (5 files), VCTK known gaps (48 files), Hillenbrand (fetch only) | The recordings are references, never truth; only silence added to them (appended, inserted or put in front) carries construction truth |

## How it was made

- **Generators:** pure Python functions with explicit sample rates and fixed seeds. Two voice
  engines: Praat's KlattGrid (through Parselmouth; `kat_speech.klattgrid`) and an LF-source model
  with Klatt cascade resonators written in NumPy (`kat_speech.lf`, Fant 1995 read in source).
- **Reproducibility:** a build is byte-identical when rerun with the pinned library versions;
  sets are immutable once written. Kept legacy signals are proven bit-identical to the 2026-09-26
  predecessor set (built for MARE) before any truth was corrected, and every correction is a separate, recorded change.
- **Truth:** what was realised, not the nominal parameter (for example realised shimmer and
  clip rate, the exact DC level of every pulse-train file).
- **Tolerances:** `release_tolerances_v1.toml`. Published values are cited and were read in
  the source (Titze 1995, Boersma 1993, Monsen & Engebretson 1983, Kent & Vorperian 2018,
  Drugman et al. 2012, Fant 1995); every other rule was derived and written down before
  any tool was scored. The full provenance is in `docs/PROVENANCE.md`.

## Human tier

| Source | Included | Reference | Licence |
| --- | --- | --- | --- |
| PTDB-TUG (TU Graz) | 20 speakers x TIMIT sa1, sa2: speech, laryngograph, reference pitch | RAPT on the laryngograph, 10 ms hop | ODbL 1.0 (own folder) |
| VCTK 0.92 (Edinburgh) | p226_016 mic1 plus 1 s / 3 s appended silence | The tool's own reading on the unpadded clip | CC BY 4.0 |
| VCTK 0.92 (Edinburgh) | Utterance 016 mic1 of p225, p226, p227, p228 with gaps of 0.05 to 1.0 s cut into the speech, background-noise versions, and 0.5 / 1.0 s of silence in front | Inserted gap times, exact to the sample; the tool's own reading on the original for lead silence | CC BY 4.0 |
| Hillenbrand et al. 1995 | Not redistributed; verified fetch from the original host | Hand-checked F1-F3 | Host's permission only |

The PTDB-TUG subset keeps its own manifest and licence file inside its folder; none of its
rows appear in the synthetic set's manifest, so the release is a collection of separately
licensed databases, not one derived database. Human recordings come from their original
projects, under the terms above; this set adds no
new recordings and identifies speakers only by the corpus codes.

## Known limitations

- **Praat grading Praat:** the KlattGrid vowels and the Praat jitter definition favour tools
  built on Praat. The per-tool truth definitions reduce this; they do not remove it. The
  LF-source vowels separate the effect of the voice engine from v1.0.1 on. In v1.0.0 they
  differed from the KlattGrid vowels in more than the source (known issue LF-01), so they could not.
- **Simple voices:** steady vowels and pulse trains, no consonants or connected synthetic speech.
  A pass shows a tool measures the property correctly in clean conditions, not in all speech.
- **Frame-dependent rules:** pitch contour, voiced frames, pauses and speech ratio need the
  tool's own hop and window to turn the rule into a number.
- **Resampled files** keep their source's truth; measuring what the resampler changed is the
  point, so they are not a second copy of the native test.
- **Human references are measurements,** with their own error (laryngograph pitch, hand-checked
  LPC formants).

## Known issues

### LF-01: the LF-source vowels have no formants above F4 (found 2026-12-17, fixed in v1.0.1)

Status: fixed in v1.0.1 (2026-12-18). The v1.0.1 files add the formants above F4; 210 audio files
change (the `lf_formants` vowels at 16 kHz and above, native and resampled) and no truth value moves.
The 8 kHz files are identical, because every formant above F4 lies above Nyquist there, and the
`lf_voice_quality` files are unchanged. v1.0.0 stays available under its own DOI and tag. The text
below describes the v1.0.0 files.

The LF-source vowels (group `lf_formants`, 75 files at five rates) are rendered with F1 to F4 only.
The KlattGrid vowels they were built to mirror also have formants above F4, one every 1100 Hz. The
truth is correct: the shipped files match a fresh render, and the cascade's resonances sit within
about 20 Hz of every stated target. But a formant tracker that looks for a fixed number of formants
in a fixed band finds nothing above F4 and places a spurious formant lower down, so every formant
above it is misnumbered. Praat's Burg analysis at its defaults (five formants below 5.5 kHz) reads
the schwa-like LF vowel as 468, 1026, 1963 and 2834 Hz against targets of 500, 1500, 2500 and
3400 Hz. With KlattGrid's upper formants added to the cascade, it reads 462, 1424, 2508 and 3532 Hz.

The group covers every voice in the set: the legacy vowels and the Hillenbrand men, women, boys and
girls targets. Women's and children's formants sit higher, so a tracker with a fixed 5.5 kHz ceiling
can be pushed further off on those files. That range effect is tested cleanly by the KlattGrid
Hillenbrand vowels (`formants_hillenbrand`), which have the full set of formants; on `lf_formants`
the two effects cannot be separated.

What this meant for v1.0.0 users: results on `lf_formants` showed how a tool copes with a vowel that has no
spectral peaks above F4. They were not a like-for-like comparison with the KlattGrid vowels, and the two groups were not
matched twins. Read v1.0.0 results on `lf_formants` that way, and say which version a table used.

What v1.0.1 does: the cascade now carries F5 to F10 at F4 + k x 1100 Hz with a bandwidth of 5% of
frequency, as KlattGrid's vowel builder sets them. Formants at or above Nyquist are left out and
flagged, as before. Truth values and tolerances are unchanged. Praat's default formant tracker,
which looks for five formants below 5.5 kHz, reads 17-22% of F1-F4 values within tolerance on the
v1.0.0 vowels at 16 kHz and above, 77-82% on the v1.0.1 vowels and 87-98% on the KlattGrid vowels
(`checks/lf01_fix_check.py`, output in `checks/lf01_fix_check.txt`). The gap that remains, largest
at F4, is not explained by the formant count: the two engines also differ in source and filter,
and this check does not separate those causes. The v1.0.0 check is `checks/lf_vowels_check.py`,
output in `checks/lf_vowels_check.txt`.

## Distribution and maintenance

- **Licences:** generated audio and metadata CC BY 4.0; code MIT, except `kat_speech.klattgrid`
  (GPL-3.0-or-later). Human folders keep their own terms. See `LICENSE`.
- **Dependencies** are declared, not bundled: NumPy, SciPy, soundfile and librosa by default.
  Parselmouth (GPL-3.0-or-later) is an optional extra, `pip install kat-speech[praat]`, needed
  only to rebuild the KlattGrid groups; it is never imported at package level, so a default
  install is MIT-only. ffmpeg is needed only for the resampled companions.
- **Versioning:** a published set is never changed. Corrections produce a new set id and are
  listed in `docs/PROVENANCE.md`.
- **Contact:** Christopher Kleingertner, Moonscape Software: chris@moonscapesoftware.ca (moonscapesoftware.ca).
- **Cite:** Kleingertner, C. (2026). KAT-Speech: Known-Answer Tests for Speech Feature Measurement
  (Version 1.0.1) [Data set]. Moonscape Software. https://doi.org/10.5281/zenodo.25393875
