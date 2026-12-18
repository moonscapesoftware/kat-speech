# Provenance

## Frozen legacy generators

`src/kat_speech/_legacy/generators.py` is a byte-for-byte copy, made 2026-12-01, of:

| | |
| --- | --- |
| Source repo | moonscapesoftware/mare-pipeline (private) |
| Source path | tools/calibration/generators.py |
| Last commit touching the file | 4d033ba560ea68b842fac10b3de339cea02b7c52 (2026-10-29) |
| mare-pipeline HEAD at copy time | e23ff33443e96896ff9ca0fec60f9d50cb98dc81 |
| SHA-256 (source and copy) | 347d365017766d65dfa580d2296e0993f0440d82b6b4ce92eaad8e31717e5daa |

`src/kat_speech/_legacy/catalogue.py` copies `signals_at` and `jsonable` from
`tools/calibration/build_asset_sets.py` with only the import changed.

## Reference set

`calset_2026-09-26_v1` (built 2026-09-27 by build_asset_sets.py; 1,266 files, 80 signals,
8 / 16 / 22.05 / 44.1 / 48 kHz native plus ffmpeg-resampled copies). Its manifest is the
equivalence target in `tests/test_legacy_equivalence.py`.

## Release design

Spec, Part 1 (coverage) and Part 2 (truth and tolerances): Claude docs, plain-text copies
in the MoonScape Software project under `claude/calset_release/`.

## Open items

- Licence decided 2026-12-01 (Chris): generated audio and metadata CC BY 4.0; code MIT, except
  src/kat_speech/klattgrid.py, GPL-3.0-or-later. Praat rendering was moved verbatim out of
  formants.py into klattgrid.py so the GPL boundary is one file; tests/test_licensing.py checks
  that it is the only module importing Parselmouth and that the non-Praat groups build with
  Parselmouth blocked. GPL text in LICENSES/ is the copy shipped with praat-parselmouth 0.4.7
  (gnu.org was unreachable from the build machine); CC BY 4.0 legal code from creativecommons.org.
- Public name decided 2026-12-02 (Chris): KAT-Speech (known-answer tests, after the
  cryptographic KAT convention). Package `kat-speech`, import `kat_speech`; PyPI, GitHub and
  Zenodo checked the same day with no clash. Earlier set ids keep their kat_speech_ names.

## Perturbation truth (kat_speech.perturbation_truth), checked 2026-12-01

Each definition was derived from the tool's source code in the cross-tool bench audits
(cross_tool_bench/fair_jitter and fair_shimmer; validation dictionary 4.12-4.15). The port
was checked against the audits' recorded results by `_CUSTODIAN/verify_truth_port.py`
(nothing re-measured):

| Definition | Checked against | Result |
| --- | --- | --- |
| Praat shimmer | bench `praat_truth`, 80 files | identical (max difference 9e-17) |
| eGeMAPS shimmer dB and jitter source rules | audit `T_src`, 120 files | identical (max difference 1e-16) |
| DisVoice shimmer | DisVoice's exact loop on each WAV (`S1`), 60 files | ratio median 1.0000, range 0.998-1.002 |
| DisVoice shimmer | DisVoice's reported output, 60 files | ratio median 1.008, range 0.980-1.011 (RAPT voicing) |
| DisVoice jitter | audit `T_fixed9` (RAPT voicing), 60 files | ratio median 1.001, range 0.960-1.093 |
| DisVoice jitter | DisVoice's reported output, 60 files | per-cell medians 0.965-1.023; single files 0.85-1.41 |

DisVoice jitter differs from the audit's figure only in which frames count as voiced: the
audit used RAPT's own voicing, this model counts frames between the first and last pulse.
Per-file spread is wide because DisVoice's jitter is a frame-level measure; the datacard
should report it as such.

`dc_fraction` is computed from the shaped pulses exactly as rendered; the audit's simpler
estimate is about 0.4 % higher because the centred convolution clips the first pulse's shape.

## Formants (kat_speech.formants), added 2026-12-01

- Legacy KlattGrid vowels (schwa-, open-, close-like) render bit-identically to the frozen
  generator at all five rates (tests/test_formants_equivalence.py).
- Hillenbrand vowels: group means of steady-state F0 and F1-F4 for /i/, /a/, /u/, /^/ (heed,
  hod, who'd, hud), men / women / children (boys and girls pooled), zeros excluded, rounded to
  1 Hz. Computed 2026-12-01 from vowdata.dat in github.com/santiagobarreda/hillenbrand_et_al_1995
  (commit 6dd44de, MIT licence, hosted with J. Hillenbrand's permission). Cite: Hillenbrand,
  Getty, Clark & Wheeler (1995), JASA 97(5), 3099-3111. Only these averages are used; no audio.
- Flutter: the render's flutter switch is on, but "Create KlattGrid from vowel" leaves the
  flutter tier empty, so no flutter is applied. Checked on the 120 Hz schwa render at 16 kHz:
  Praat point-process jitter 0.04 %, period SD 0.03 % of the mean (measurement noise).
- Formants at or above 90 % of Nyquist are flagged `in_band: false` in truth rather than
  removed: at 8 kHz, F4 for 11 of 15 vowels and F3 for the children's /i/.

## Pitch family (kat_speech.pitch) and F2 movement, added 2026-12-01

- KlattGrid contour voices (steady 120, glide 100-160, vibrato 140/10/1.5 and 220/15/2) and the
  three F2-movement voices are rendered with the same tier formulas as the frozen validation
  dictionary 4.68 script (mare-pipeline/_custodian/pitch_f2_kat.py, sha256 3211a510..., hash
  re-checked 2026-12-01). `_CUSTODIAN/verify_pitch_port.py` loads that script and compares its
  renders with KAT-Speech at 16 kHz: 7 of 7 identical, sample for sample.
- Pulse glides (legacy t18) and steady pulse voices (legacy t19) are bit-identical to the frozen
  generator at all five rates (tests/test_pitch_equivalence.py).

## File writing

Float WAVs are written with scipy's writer. libsndfile adds a PEAK chunk with a timestamp to
float WAVs, so the float files of calset_2026-09-26_v1 have build-time-dependent file hashes
(their audio content is unaffected). The new sets' files are byte-identical on every rebuild.

## Remaining legacy signals moved, 2026-12-01

28 legacy functions and 2 truth helpers were copied character for character (by syntax-tree
extraction from the frozen file, sha256 347d3650...) into timing, spectrum, energy, coupling,
room, periodicity and formant_steps. Only the two private truth helpers were renamed
(`_pause_truth` -> `pause_truth`, `_nviv_truth` -> `nviv_truth`). tests/test_legacy_moves.py
proves all 45 kept suite signals per rate, the 3 band-noise assets and the 7 legacy resonator
vowels identical at all five rates, with identical truth, and that the same 7 cells at 8 kHz
(GNE, decay tails) cannot be built. Truth text is still the legacy wording; MARE-specific
descriptions are reworded in a later truth change.

Dropped by decision (spec Part 1): MDCT block spikes, the periodic 100 Hz signal, the pure
statistics samples, synthetic speech-pause patterns and cascade-resonator formant vowels.

## Truth fixes for the moved groups, 2026-12-01 (signals unchanged)

Listed per signal in `legacy_catalogue.TRUTH_CHANGES` and checked on the written signals in
tests/test_legacy_moves.py:
- Alias signals: realised alias share added. The 12-16 kHz band is empty below 24 kHz, so at
  8, 16 and 22.05 kHz the share is 0, not the nominal 0.1 / 0.3 / 0.6 the legacy truth gave
  (checked by periodogram on every rate).
- Teager tone: exact identity value 0.49 sin^2(2 pi 500 / sr), checked sample by sample.
- CPPS noise series: realised SNR from the series' own noise draws (rebuild proven equal to the
  written files); HNR truth = SNR, scored at +/-3 dB only where 0-40 dB (register
  HNR_synthetic_known_SNR). At 16 kHz: 11.9 / 2.4 / -3.7 dB, so the noisiest level is report-only.
- Band noise: exact power-weighted centroid of the whole signal (white 4 kHz about 1.0 kHz,
  pink about 0.28 kHz at 16 kHz; the 100 Hz carrier pulls both down).
- MARE-specific wording replaced: white noise is the null (any voice-measure value fails);
  short tones and white noise are scored by ordering (tone < white).

## Channel faults and creak (added 2026-12-01)

- channel.py: G.711 mu-law and A-law per the Sun Microsystems g711.c reference; matches CPython audioop for all 65,536 16-bit inputs (tested where audioop exists). Clipping at three target rates and a DC offset step.
- 16-bit grid: libsndfile 1.2.2 writes float x as floor(x * 32768) clipped to [-32768, 32767] (measured 2026-12-02; an earlier note here said round, which the on-grid channel tests could not tell apart). The clipping and G.711 signals are built on that grid (v / 32768), so their float and 16-bit files hold identical values and one truth record covers both; clipped samples are decided before rounding and sit at +/-32767. The DC-offset signal is not on the grid (truth: realised mean to one step).
- creak.py: creak_steady is scored (period truth from construction); creak_irregular and creak_doubled are report_only, because tools legitimately disagree on whether a doubled pattern is one period or two. Truth records give both the pulse rate and the pattern rate.
- Tolerances for clipping, dc_offset, codec_lattice, creak_steady and glottal_closures are in release_tolerances_v1.toml.

## Second engine: LF source (added 2026-12-01)

- lf.py: Liljencrants-Fant glottal flow derivative (Fant, Liljencrants & Lin 1985) shaped by Rd, through Klatt-style two-pole cascade resonators with unity gain at 0 Hz. Plain NumPy/SciPy; no Praat anywhere in the path (a test builds a vowel with Parselmouth blocked).
- The Rd-to-(Ra, Rk, Rg) mapping is Fant (1995), STL-QPSR 36(2-3):119-156, read in source 2026-12-01: Eqs. 2-3 for Ra and Rk, Rg solved from Eq. 4 as the paper recommends (p. 122); OQ = (1 + Rk) / (2 Rg) per Fig. 1. Copy in the MARE library folder. No scored truth depends on it: F0, GCI times and formant targets come from construction, and the Rd ordering is checked on the exact source H1-H2 of every file.
- The flow-return condition is solved in closed form (open-phase and return-phase integrals), tested to 1e-12.
- Every period is a whole number of samples: F0 = sr / N exactly, jitter and shimmer exactly zero.
- GCI sidecar (_gci.csv): one row per period, at te (the LF instant of main excitation). At high Rd the sampled minimum of the derivative can fall a few samples before te (3.8 samples at 48 kHz for Rd 2.7, i.e. 0.08 ms, inside the 0.25 ms GCI window).
- lf_formants (scored) repeats the 3 legacy and 12 Hillenbrand targets; each truth names its KlattGrid twin, so a tool's error can be compared across engines. Correction 2026-12-17 (known issue LF-01, docs/DATACARD.md): the cascade has F1-F4 only while the KlattGrid twins also have formants above F4, so the two are not twins for formant trackers; found by the KAT-Speech benchmark and confirmed by checks/lf_vowels_check.py; no file or truth value changed in v1.0.0. Fixed in v1.0.1 (2026-12-18): the cascade now carries F5-F10 at F4 + k x 1100 Hz as KlattGrid does; 210 audio files replaced, none at 8 kHz, truth unchanged; checks/lf01_fix_check.py. Formants at or above Nyquist are left out of the cascade and flagged.
- lf_voice_quality (ordering): the schwa-like vowel at Rd 0.3 / 0.6 / 1.0 / 1.7 / 2.7; source H1-H2 runs -4.0 to 19.3 dB.

## High voices, noise ladder and level steps (added 2026-12-14)

Gap review of the release (2026-12-14): the synthetic F0 settings stopped near 250 Hz, noise appeared only in the HNR/CPPS series and the nulls, and no group checked a level reading. Three additions, all at the five native rates with float and 16-bit files:

- High voices (kat_speech.high_voice): pitch_high (exact-period pulses at F0 300 / 400 / 500 Hz, nearest whole-sample period; scored at 5e-4 relative, Boersma 1993), jitter_high and shimmer_high (the jitter_pulses and shimmer_pulses generators at those F0s, levels 0 / 0.5 / 2 / 5 %, seeds 1-3; level 0 report-only; Titze 1995 tolerances unchanged; eGeMAPS truth computed with the nominal F0), formants_high (KlattGrid vowels with the Hillenbrand children's iy / ah / uw formant means at those F0s; F0 / 4 per formant, Kent and Vorperian 2018; formants above 90 % of Nyquist flagged as before). 420 signals.
- Noise ladder (kat_speech.noise_ladder, group noise_snr, report-only): the invariance bases exact_period_120, klatt_schwa and shimmer_2pct plus a jitter_2pct base (jitter_pulses j0.020 seed 1), with seeded white Gaussian noise at 30 / 20 / 10 dB SNR (whole-clip mean power ratio, realised exactly before float32 rounding). Where the noisy clip would pass 0.99 the whole clip is scaled down and the gain recorded (13 schwa files, gain 0.71 to 0.98). Truth is the reference's, carried as reference_truth. 60 signals.
- Level steps (kat_speech.level, group level_steps, scored): the schwa-like vowel scaled to -16 dBFS RMS (re amplitude 1), then halved four times (exact in float). Rule: power-based level measures read 20 log10 2 = 6.0206 dB per step within 0.01 dB (every frame's power falls by exactly 4; the 16-bit copies move a step by under 0.001 dB, tested); compressive loudness measures must decrease strictly. Truth also gives dB re 20 uPa for tools that read samples as pascals. Top-step peaks 0.37 to 0.39. 25 signals.
- Build check of the new groups alone (scratch, 2026-12-14): 505 signals, 0 not constructible, 1,616 audio files with 606 resampled, 177 MB, 49 s.
- Spectral tilt (kat_speech.spectral_tilt, group spectral_tilt, ordering; added the same day on Chris's go-ahead, since eGeMAPS and MARE both report alpha ratio): harmonic complexes at F0 110 Hz with harmonics to 5 kHz (0.45 x sr where lower: 3.6 kHz at 8 kHz, flagged band_limited), harmonic h at amplitude h ** (tilt / 6.0206) for tilts 0 / -3 / -6 / -9 / -12 dB per octave, Schroeder phases, peak 0.5, 1 s. Truth from the component amplitudes: alpha ratio (power 50-1000 Hz over 1-5 kHz, Eyben et al. 2016 bands), Hammarberg index (strongest harmonic 0-2 kHz minus 2-5 kHz), least-squares slopes of harmonic level over 0-500 and 500-1500 Hz. Rule: strict order across the five tilts in the direction of the tool's definition; no numeric tolerance (window leakage at band edges, valleys in regressions). The exact definitions openSMILE uses are to be read in its source in the benchmark's definition audit. 25 signals.

## Human tier (added 2026-12-01)

Human recordings are references, never truth, and carry their own licences, kept apart from the synthetic set. No human audio is stored in the repository; only checksum lists are.

- PTDB-TUG subset (kat_speech.human.ptdb): all 20 speakers x TIMIT sa1 and sa2 = 40 utterances, microphone + laryngograph (48 kHz) + RAPT reference .f0 (32 ms window, 10 ms hop; columns from the PTDB-TUG report section 7.2). 120 files, 58.6 MB, byte-identical copies verified against ptdb_subset_files.csv. Licence: ODbL 1.0 / DbCL 1.0 (TU Graz SPSC page), so the subset is offered under ODbL in its own folder with LICENCE.txt. Role: report_only.
- Hillenbrand et al. (1995) (kat_speech.human.hillenbrand): not bundled. The GitHub host (santiagobarreda/hillenbrand_et_al_1995) states the recordings are hosted with permission from Jim Hillenbrand; the repository's MIT licence (Barreda 2024) does not license the recordings for redistribution by others. Ships a fetch script pinned to commit 6dd44de: the archive (21,748,822 bytes, sha256 25605485...) and all 1,668 tokens are verified before extraction. Download from the pinned URL checked byte-identical to the local copy on 2026-12-01.
- Excluded: CSTR FDA (no licence stated; internal use only). CMU ARCTIC packed releases (speech only, no laryngograph channel; adds nothing over the synthetic set).
- VCTK speech plus silence (kat_speech.human.vctk): p226_016 mic1 (48 kHz, 8.21 s) unchanged, plus 1 s and 3 s of appended zeros or seeded -60 dBFS noise; 5 files. Input is the clip MARE's suite Test 5 Part A used (mare-pipeline tests/real_audio_fixtures, PACC-T "clean" copy), SHA-256 4b3124fb... pinned. Rule r0 * T / (T + P) with tolerance hop / (T + P) (register speech_ratio_real). Licence CC BY 4.0 with attribution and a statement of changes in the folder. Verified 2026-12-01: byte-identical to wav48_silence_trimmed/p226/p226_016_mic1.flac inside VCTK-Corpus-0.92.zip (nested in D:\Dataset Archive\VCTK - COMPLETE.zip); transcript recorded in the source block.
- VCTK known gaps (kat_speech.human.vctk_gaps, added 2026-12-14): utterance 016 (the rainbow-passage sentence of the speech-ratio clip), microphone 1, of p225 (F), p226 (M), p227 (M), p228 (F), 48 kHz, each kept unchanged as a reference. Four gaps per clip are cut into ongoing speech at points chosen without any detector: a 10 ms grid, 0.4 s from the ends, 1.0 s apart, every frame within 100 ms on both sides within 20 dB of the clip's 95th-percentile level, drawn with a fixed seed. Gap lengths 0.2 / 0.3 / 0.5 / 1.0 s (gaps_real, scored) and 0.05 / 0.08 / 0.1 / 0.15 s at the same points (gaps_real_short, report_only), each filled with digital zeros or seeded -60 dBFS white noise; the long set with seeded white noise over the whole clip at 40 / 30 / 26 / 20 / 12 dB below its loudest 10 ms frame (gaps_real_background, report_only; no gain change was needed); 0.5 s and 1.0 s of zeros before the speech (lead_silence_real, scored as l0 + P). 48 files, 7.2 min, 83.4 MB (32-bit float). Truth: gap start and end in the output timeline, exact to the sample; removing the gaps returns the source exactly (tested). Inputs extracted from VCTK-Corpus-0.92.zip (nested in D:\Dataset Archive\VCTK - COMPLETE.zip) on 2026-12-14, SHA-256 and lengths pinned; p226's clip is byte-identical to the speech-ratio clip. Short gaps are report-only because detectors bridge silences under about 0.2 s on purpose (Heldner and Edlund 2010, read in source: under 180 ms, so stop closures are not counted as pauses). Origin: the known-gap method of Chris's DrivenData gap-recovery work, rewritten here with a detector-free cut rule; no competition data, child speech or JIBO material is used. Licence CC BY 4.0 with attribution and a statement of changes in the folder.

## Resampled companion set (added 2026-12-01)

- kat_speech.resample, built by `python -m kat_speech.build ... --ffmpeg [PATH]`: from the native 16-bit files, 48 kHz -> 8 / 16 / 22.05 / 44.1 kHz and 16 kHz -> 44.1 / 48 kHz, as in calset_2026-09-26_v1.
- Resampler: ffmpeg libswresample defaults (the PACC-T codec study's). Template adds -c:a pcm_s16le, bit-exact flags and -map_metadata -1, so files are byte-reproducible for one ffmpeg build. Checked 2026-12-01 (ffmpeg 8.1, libswresample 6.3.100): sample data identical to v1's plain template; only the WAV header differs (34 bytes of encoder metadata).
- Truth of a resampled file = truth of its pre-resample source, marked truth_refers_to; a rate_note flags formants at or above 90 % of the new Nyquist (the native file at that rate is then the valid test).
- ffmpeg is a user-installed requirement, not bundled; the header records its version and libswresample build.

## Builds

- calset_release_2026-12-02_rc1 (commit 471df86), C:\Alexandria\training\Datasets\mare_calibration_sets\.
  1,863 signals (7 not constructible at 8 kHz), 5,970 audio files of which 2,244 resampled
  (ffmpeg 8.1, libswresample 6.3.100), human tier (PTDB-TUG subset 40 utterances, VCTK 5 files,
  Hillenbrand pointer); 738 MB; built in 173 s. Verified: every manifest checksum and rate,
  human-folder checksums, no absolute paths or user names in the manifest, and a rebuild of one
  signal per group (43 groups, 215 records with resampling) byte-identical. Release candidate,
  not published.

## Review fixes, 2026-12-02 (external review of the datacard)

- Parselmouth moved from the default dependencies to an optional extra, `kat-speech[praat]`; a
  default install is MIT-only. Building a KlattGrid signal without it raises an ImportError
  naming the extra.
- Null rule made explicit in the register: any number fails, 0.0 included; NaN, null / None, an
  omitted field or an explicit undefined flag is a valid non-output.
- Datacard: footprint table (rc1: 5,970 synthetic WAV files, 690 MB, plus the human tier, 68 MB),
  the three reference vowels and the legacy groups named without MARE shorthand, the PTDB-TUG
  separate-manifest arrangement stated, Drugman et al. dated 2012.
- Checked while fixing the datacard (rc1 files): libsndfile truncates (floor) when writing
  16-bit, so float and 16-bit copies differ by under one step with a half-step mean offset, not
  "the same values". Six legacy signals peak at or above full scale at every rate and clip in
  their 16-bit copies (white noise null 4.3, entropy white noise 3.5, CPPS pure noise 2.2;
  entropy tones and bare group-delay train 1.0). Fixed the same day (Chris approved): legacy_catalogue.LEVEL_CHANGES rescales those six
  signals, whole-signal gain only (noise to peak 0.7, tones and the bare train to 0.99), with the
  gain in each truth record. tests/test_legacy_moves.py checks each is exactly the legacy signal
  times that gain, that the list is exactly the released signals that reached full scale, and
  that no signal in the catalogue reaches full scale.
- kat-speech_2026-12-02_rc2 (commit c84504a), same folder. First build under the KAT-Speech name,
  after the level fix. Same 1,863 signals and 5,970 audio files; built in 243 s. Verified as rc1
  (all checksums, no absolute paths, one-per-group rebuild byte-identical). Against rc1, exactly
  66 records changed audio: the six rescaled signals at five rates (30 native) and their
  resampled copies (36). No native signal's 16-bit copy now differs from its float file by more
  than one step. Release candidate, not published.
- kat-speech_2026-12-14_rc3 (commit 63e62f5), same folder. First build with the groups added
  2026-12-14. 2,393 signals (7 not constructible at 8 kHz, as before), 7,666 synthetic audio files
  of which 2,880 resampled (ffmpeg 8.1, libswresample 6.3.100); human tier PTDB-TUG subset,
  VCTK speech plus silence, VCTK known gaps (48 files) and the Hillenbrand pointer; 7,799 WAV
  files, 1,041 MB. Verified: every manifest and human-folder checksum, no absolute paths or user
  names in the manifest, one signal per group rebuilt byte-identical (50 groups). Against rc2:
  all 4,114 shared records identical in audio and truth, none removed; the PTDB-TUG, VCTK
  speech-plus-silence and Hillenbrand folders byte-identical. New records (with resampled copies):
  pitch_high 33, jitter_high 396, shimmer_high 396, formants_high 99, noise_snr 132, level_steps 55,
  spectral_tilt 55. Release candidate, not published.
- kat-speech_v1.0.0 (commit af33a85), same folder: the release. Package version 1.0.0, DOI
  10.5281/zenodo.25214361 (reserved on Zenodo 2026-12-14). Verified as rc3, and against rc3 all
  5,280 records identical in audio and truth and all four human folders byte-identical: only the
  header's package version differs. Packed for Zenodo as four zip archives (core with native set,
  manifest, Hillenbrand pointer, documents and licences; resampled; human VCTK; human PTDB-TUG
  subset kept apart under ODbL) with SHA256SUMS.txt; every set file is in exactly one archive.
- Contact address (2026-12-14, before publication): the repository's author and committer address
  was corrected to chris@moonscapesoftware.ca throughout the local history (file contents
  unchanged); the commit ids cited in this file are the corrected ones. The contact address is
  also in CITATION.cff and the datacard.

