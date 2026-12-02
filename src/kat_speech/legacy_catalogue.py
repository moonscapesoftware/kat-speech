"""Catalogue entries for the legacy suite signals moved into property modules.

Each entry repeats the frozen suite's call (same function, arguments and seed) through the new
modules, with the group and role decided in spec Parts 1 and 2. Labels are the legacy labels,
so tests/test_legacy_moves.py can match every entry to its legacy signal. Dropped by decision
(spec Part 1): MDCT spikes (t15), the periodic 100 Hz signal (t08), pure statistics (t09),
synthetic speech-pause patterns and cascade-resonator formant vowels.

Truth is the legacy truth except where TRUTH_CHANGES says otherwise (tool-neutral wording and
realised values, 2026-12-01). Signals are the legacy signals except the six in LEVEL_CHANGES,
rescaled 2026-12-02 so they no longer clip when written as 16-bit (decided by Chris after the
datacard review); only their level changes, never their shape.

A row whose signal cannot be built at a rate (a band edge at or above Nyquist) raises
ValueError when built; the build records it as not constructible (an expected limit).
"""

from __future__ import annotations

import numpy as np

from kat_speech import coupling as cp
from kat_speech import energy as en
from kat_speech import formant_steps as fs
from kat_speech import periodicity as pe
from kat_speech import room as rm
from kat_speech import spectrum as spc
from kat_speech import timing as tm

CPPS_FORMANTS = [(700, 80), (1220, 90), (2600, 100)]


def _cpps_noise(sr, i):
    clean = pe.synth_clean_vowel_cpps(120.0, 2.0, sr, formants=CPPS_FORMANTS, seed=1)
    return pe.cpps_noisy_series(clean)[i]


def _cpps_noise_truth(sr, i, lvl):
    """Realised SNR of the noisy CPPS vowel; Boersma (1993): measured HNR within a few dB (3 dB,
    register HNR_synthetic_known_SNR) of the underlying SNR for 0-40 dB."""
    clean = pe.synth_clean_vowel_cpps(120.0, 2.0, sr, formants=CPPS_FORMANTS, seed=1)
    snr = pe.noise_series_snr_db(clean)[i]
    return {"noise_sd": lvl, "snr_db_realised": snr, "hnr_truth_db": snr,
            "hnr_tolerance_db": 3.0 if 0.0 <= snr <= 40.0 else None,
            "hnr_scored": bool(0.0 <= snr <= 40.0),
            "note": "clean vowel is on a 1/f0 sample grid (small rounding jitter), so its own HNR is finite"}


TONE_TRUTH = {"expected": "spectral entropy at its minimum for the estimator", "ordering": "tone < white noise"}
NULL_TRUTH = {"expected": "no voicing: pitch, jitter, shimmer, HNR and formants have no valid value",
              "pass_rule": "any numeric value for those measures fails (spec Part 2, decided 2026-12-01)"}

# Truth keys that deliberately differ from the legacy truth (signals are unchanged), with the reason.
TRUTH_CHANGES = {
    "tone_1000hz_32ms": "MARE residual-entropy target replaced by tool-neutral wording and ordering",
    "tone_2000hz_32ms": "as tone_1000hz_32ms",
    "white_32ms": "as tone_1000hz_32ms",
    "white_1s": "retired MARE phase-coherence target replaced by the null rule",
    "two_band_alias0.1": "realised share added: the alias band is empty below 24 kHz",
    "two_band_alias0.3": "as two_band_alias0.1",
    "two_band_alias0.6": "as two_band_alias0.1",
    "two_band_alias_gate": "MARE gate wording replaced by the band's presence rule; realised share added",
    "teo_smooth_500hz": "exact Teager identity value replaces MARE wording",
    "cpps_noise_0.05": "realised SNR and HNR truth added",
    "cpps_noise_0.15": "as cpps_noise_0.05",
    "cpps_noise_0.3": "as cpps_noise_0.05",
}

# Signals whose float peak reached or passed full scale, so their 16-bit copies clipped (rc1,
# every rate): label -> target peak. The whole signal is scaled by target / legacy peak; no
# truth depends on absolute level (null rule, entropy ordering, CPPS ordering, modgd ordering).
LEVEL_CHANGES = {
    "white_1s": 0.7,          # legacy peak about 4.3: 16-bit copy clipped heavily
    "white_32ms": 0.7,        # about 3.5
    "cpps_pure_noise": 0.7,   # about 2.2
    "tone_1000hz_32ms": 0.99, # peak 1.0: clipped by one step at the peak
    "tone_2000hz_32ms": 0.99,
    "glottal_modgd_bare": 0.99,
}


def rescale(sig, target_peak):
    """Scale a whole signal to target_peak, keeping its dtype; returns (signal, gain)."""
    x = np.asarray(sig)
    gain = float(target_peak / np.max(np.abs(x.astype(np.float64))))
    return (x.astype(np.float64) * gain).astype(x.dtype), gain


# (family, group, role, label, fn(sr) -> signal or (signal, vad_end_s), truth or truth(sr), min_sr)
SUITE_ROWS = [
    ("spec", "spectral_entropy", "ordering", "tone_1000hz_32ms",
     lambda sr: spc.tone_32ms(1000.0, sr), TONE_TRUTH, 0),
    ("spec", "spectral_entropy", "ordering", "tone_2000hz_32ms",
     lambda sr: spc.tone_32ms(2000.0, sr), TONE_TRUTH, 4001),
    ("spec", "spectral_entropy", "ordering", "white_32ms",
     lambda sr: spc.white_32ms(sr), {"expected": "spectral entropy near its maximum for the estimator",
                                     "ordering": "tone < white noise"}, 0),
    ("null", "white_noise", "null", "white_1s",
     spc.white_1s, NULL_TRUTH, 0),
    ("coup", "phase_coupling", "ordering", "qpc_coupled",
     lambda sr: cp.synth_qpc_signal(500.0, 1200.0, sr, 2.0, True, 1),
     {"f_a": 500.0, "f_b": 1200.0, "coupled": True}, 3401),
    ("coup", "phase_coupling", "ordering", "qpc_uncoupled",
     lambda sr: cp.synth_qpc_signal(500.0, 1200.0, sr, 2.0, False, 1),
     {"f_a": 500.0, "f_b": 1200.0, "coupled": False}, 3401),
    *[("coup", "group_delay", "ordering", f"glottal_modgd_{k}",
       (lambda sr, k=k: cp.glottal_modgd_set(sr)[k]),
       {"resonance_1000hz_bw": {"bare": None, "sharp": 30.0, "broad": 300.0}[k]}, 0)
      for k in ("bare", "sharp", "broad")],
    *[("spec", "hf_power_share", "scored", f"two_band_hf{hf}",
       (lambda sr, hf=hf: spc.synth_two_band(1 - hf, sr, seed=1)), {"hf_power_frac": hf}, 0)
      for hf in (0.2, 0.5, 0.8)],
    ("spec", "hf_power_share", "scored", "two_band_sr_sweep_hf0.5",
     lambda sr: spc.synth_two_band(0.5, sr, seed=2), {"hf_power_frac": 0.5}, 0),
    *[("spec", "alias_share", "scored", f"two_band_alias{a}",
       (lambda sr, a=a: spc.synth_two_band_alias(a, sr, seed=1)),
       (lambda sr, a=a: {"alias_power_frac": a, "alias_share_realised": spc.alias_share_realised(a, sr)}),
       32000)
      for a in (0.1, 0.3, 0.6)],
    ("spec", "alias_share", "scored", "two_band_alias_gate",
     lambda sr: spc.synth_two_band_alias(0.3, sr, seed=2),
     (lambda sr: {"alias_power_frac": 0.3, "alias_share_realised": spc.alias_share_realised(0.3, sr),
                  "expected": "alias band (12-16 kHz) present only when the rate is 32 kHz or more"}), 0),
    *[("coup", "gne_coupling", "ordering", f"gne_coupled_{m}hz",
       (lambda sr, m=m: cp.synth_gne_coupled(2.0, sr, mod_freq=m, seed=1)),
       {"coupled": True, "mod_hz": m}, 0) for m in (3.0, 5.0, 8.0)],
    ("coup", "gne_coupling", "ordering", "gne_uncoupled",
     lambda sr: cp.synth_gne_uncoupled(2.0, sr, seed=2), {"coupled": False}, 0),
    ("timing", "rhythm_nviv", "scored", "intensity_regular",
     lambda sr: tm.synth_intensity_pulses([0.3] * 6, sr, seed=1), tm.nviv_truth([0.3] * 6), 0),
    ("timing", "rhythm_nviv", "scored", "intensity_irregular",
     lambda sr: tm.synth_intensity_pulses([0.2, 0.4] * 3, sr, seed=2), tm.nviv_truth([0.2, 0.4] * 3), 0),
    ("timing", "pauses", "scored", "pauses_equal",
     lambda sr: tm.synth_pause_pattern([0.5] * 4, [0.2] * 3, sr, seed=1),
     tm.pause_truth([0.5] * 4, [0.2] * 3), 0),
    ("timing", "pauses", "scored", "pauses_varied",
     lambda sr: tm.synth_pause_pattern([0.5] * 5, [0.1, 0.2, 0.3, 0.4], sr, seed=2),
     tm.pause_truth([0.5] * 5, [0.1, 0.2, 0.3, 0.4]), 0),
    ("timing", "breath_in_pauses", "ordering", "breath_0.0",
     lambda sr: tm.synth_breath_pattern_ihr([0.5] * 3, [0.5] * 2, sr, breath_amplitude=0.0, seed=1),
     {"breath_amplitude": 0.0}, 0),
    *[("timing", "breath_in_pauses", "ordering", f"breath_{a}",
       (lambda sr, a=a: tm.synth_breath_pattern_ihr([0.5] * 3, [0.5] * 2, sr, breath_amplitude=a, seed=2)),
       {"breath_amplitude": a}, 0) for a in (0.01, 0.02, 0.03, 0.05)],
    ("energy", "teager", "scored", "teo_smooth_500hz",
     lambda sr: en.synth_smooth_tone_teo(500.0, 1.0, sr),
     (lambda sr: {"teager_identity": "x[n]^2 - x[n-1] x[n+1] = A^2 sin^2(2 pi f / sr) at every sample",
                  "amplitude": 0.7, "freq_hz": 500.0,
                  "teager_value": float(0.49 * np.sin(2 * np.pi * 500.0 / sr) ** 2),
                  "expected_bands": "no energy in either noise band"}), 0),
    ("energy", "teager_bands", "ordering", "teo_noise_low_band",
     lambda sr: en.synth_turbulent_noise_teo(500, 2500, 1.0, sr, seed=1), {"band_hz": [500, 2500]}, 5001),
    ("energy", "teager_bands", "ordering", "teo_noise_high_band",
     lambda sr: en.synth_turbulent_noise_teo(3500, 7500, 1.0, sr, seed=2), {"band_hz": [3500, 7500]}, 15001),
    ("form", "formant_steps", "ordering", "velocity_static",
     lambda sr: fs.synth_vowel_velocity(120.0, 1.0, sr, formants=[(500, 80), (1500, 100), (2500, 120)]),
     {"f1_steps": None}, 0),
    ("form", "formant_steps", "ordering", "velocity_stepped_f1",
     fs.stepped_f1_velocity, {"f1_steps_hz": [400, 800, 400, 800], "seg_s": 0.3}, 0),
    *[("room", "decay_tails", "ordering", lab,
       (lambda sr, lf=lf, hf=hf, s=s: rm.synth_decay_tail_drr(lf, hf, 1.0, sr, seed=s)),
       {"lf_decay": lf, "hf_decay": hf}, 0)
      for lab, lf, hf, s in (("drr_hf_fast", 0.0005, 0.01, 1), ("drr_equal", 0.005, 0.005, 2),
                             ("drr_lf_fast", 0.01, 0.0005, 3))],
    ("energy", "noise_floor", "ordering", "floor_consistent",
     lambda sr: en.synth_silent_frame_pattern(1.0, sr, True, seed=1), {"consistent": True}, 0),
    ("energy", "noise_floor", "ordering", "floor_inconsistent",
     lambda sr: en.synth_silent_frame_pattern(1.0, sr, False, seed=2), {"consistent": False}, 0),
    ("period", "cpps_series", "ordering", "cpps_clean",
     lambda sr: pe.synth_clean_vowel_cpps(120.0, 2.0, sr, formants=CPPS_FORMANTS, seed=1),
     {"expected": "highest CPPS"}, 0),
    *[("period", "cpps_series", "ordering", f"cpps_noise_{lvl}",
       (lambda sr, i=i: _cpps_noise(sr, i)), (lambda sr, i=i, lvl=lvl: _cpps_noise_truth(sr, i, lvl)), 0)
      for i, lvl in enumerate((0.05, 0.15, 0.3))],
    ("period", "cpps_series", "ordering", "cpps_pure_noise",
     pe.cpps_pure_noise, {"expected": "lowest CPPS"}, 0),
]

# Band-limited noise with a 100 Hz carrier (legacy noise_* assets); truth from make_bandlimited_noise.
NOISE_ROWS = [("white", 4000.0), ("white", 6000.0), ("pink", 4000.0)]

# Legacy resonator vowels (pulse trains through the three legacy resonators, seed 42), report-only:
# superseded for F0 by the exact-period group and for jitter by the 10-seed groups, kept for continuity.
LEGACY_VOWEL_F0S = (100.0, 120.0, 150.0, 220.0)
LEGACY_VOWEL_JITTERS = (0.005, 0.02, 0.05)
