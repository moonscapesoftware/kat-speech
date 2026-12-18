"""A second voice engine with no Praat inside: LF glottal source and Klatt cascade resonators.

Why: every voiced file elsewhere in the set comes from one of two generators (the legacy
pulse trains or Praat's KlattGrid). A tool can pass both and still be tuned to their quirks.
This module rebuilds the same targets from published equations in plain NumPy/SciPy.
Known issue LF-01 (2026-12-17, docs/DATACARD.md): the first release rendered the formant vowels
with F1-F4 only, while KlattGrid adds formants above F4, so formant trackers read an LF vowel and
its KlattGrid twin differently (the LF vowel's truth was still correct). Fixed by
`upper_formants=True` (the default for `lf_vowel`): the cascade now carries the same formants as
the KlattGrid twin. The Rd voice-quality files keep the F1-F4 cascade, so they are unchanged.

Source: the Liljencrants-Fant (LF) model of the glottal flow derivative (Fant, Liljencrants &
Lin 1985), shaped by the single parameter Rd (Fant 1995, STL-QPSR 36(2-3), read in source: Eqs. 2-3 give
Ra and Rk; Rg is solved from Eq. 4, the approach the paper recommends on p. 122 "to ensure
conformity with the LF model"; Rd 0.3-2.7 is the paper's normal range, Fig. 2):
    Ra = (-1 + 4.8 Rd) / 100,  Rk = (22.4 + 11.8 Rd) / 100,
    Rg = Rk / (4 (0.11 Rd / (0.5 + 1.2 Rk) - Ra))
    tp = T0 / (2 Rg),  te = tp (1 + Rk),  ta = Ra T0
Open phase   E(t) = E0 exp(alpha t) sin(pi t / tp),             0 <= t <= te
Return phase E(t) = -Ee / (eps ta) (exp(-eps (t - te)) - exp(-eps (T0 - te))),  te < t <= T0
with Ee = 1, eps from eps ta = 1 - exp(-eps (T0 - te)), and alpha chosen so the flow returns
to zero at the end of every period (the derivative integrates to zero). Both integrals are
closed-form; alpha is found by root search on them.

Every period is a whole number of samples, so F0 = sr / N exactly and jitter is exactly zero.
The main excitation (the glottal closure instant, GCI) is at te in each period; the sidecar
gives its exact time and nearest sample.

Vocal tract: two-pole digital resonators in cascade (Klatt 1980), each with unity gain at 0 Hz
(A = 1 - B - C). Formants at or above Nyquist cannot be realised and are left out of the
cascade; truth flags them exactly as for the KlattGrid vowels.

Pure functions only: explicit sample rate, no randomness, no file I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import brentq
from scipy.signal import lfilter

from kat_speech import formants as fm

PEAK = 0.7
MAX_ORAL_FORMANTS = 10  # KlattGrid renders oral formants 1-10 (kat_speech.klattgrid, oral_formant_range)
RD_LEVELS = (0.3, 0.6, 1.0, 1.7, 2.7)  # pressed .. modal .. breathy; Fant (1995) Fig. 2 normal range
MODAL_RD = 1.0


@dataclass(frozen=True)
class LFTiming:
    rd: float
    t0: float
    ra: float
    rk: float
    rg: float
    tp: float
    te: float
    ta: float
    alpha: float
    eps: float
    e0: float

    @property
    def open_quotient(self) -> float:
        """OQ = te / T0 = (1 + Rk) / (2 Rg), Fant (1995) Fig. 1 (excludes the return phase)."""
        return self.te / self.t0


def rd_to_r(rd: float) -> Tuple[float, float, float]:
    """Fant (1995): Ra, Rk from Eqs. 2-3 (Fant et al. 1994 regressions); Rg from Eq. 4,
    Rd = (1/0.11)(0.5 + 1.2 Rk)(Rk / (4 Rg) + Ra), solved for Rg."""
    ra = (-1.0 + 4.8 * rd) / 100.0
    rk = (22.4 + 11.8 * rd) / 100.0
    rg = rk / (4.0 * (0.11 * rd / (0.5 + 1.2 * rk) - ra))
    return ra, rk, rg


def _open_area(alpha: float, wg: float, te: float) -> float:
    """Integral of exp(alpha t) sin(wg t) over [0, te]."""
    return (np.exp(alpha * te) * (alpha * np.sin(wg * te) - wg * np.cos(wg * te)) + wg) / (alpha**2 + wg**2)


def lf_timing(rd: float, t0: float) -> LFTiming:
    ra, rk, rg = rd_to_r(rd)
    tp = t0 / (2.0 * rg)
    te = tp * (1.0 + rk)
    ta = ra * t0
    if not 0 < tp < te < t0:
        raise ValueError(f"Rd={rd} gives an invalid LF timing (tp={tp}, te={te}, T0={t0})")
    tb = t0 - te
    eps = brentq(lambda e: e * ta - 1.0 + np.exp(-e * tb), 1e-9 / ta, 1e3 / ta)
    wg = np.pi / tp
    ret_area = -(1.0 / (eps * ta)) * ((1.0 - np.exp(-eps * tb)) / eps - tb * np.exp(-eps * tb))

    def balance(alpha: float) -> float:
        e0 = -1.0 / (np.exp(alpha * te) * np.sin(wg * te))
        return e0 * _open_area(alpha, wg, te) + ret_area

    alpha = brentq(balance, -50.0 / t0, 200.0 / t0)
    e0 = -1.0 / (np.exp(alpha * te) * np.sin(wg * te))
    return LFTiming(rd, t0, ra, rk, rg, tp, te, ta, float(alpha), float(eps), float(e0))


def lf_period(timing: LFTiming, n: int, sr: int) -> np.ndarray:
    """One period of the flow derivative sampled at t = k / sr, k = 0 .. n-1."""
    t = np.arange(n) / sr
    tm = timing
    wg = np.pi / tm.tp
    out = np.empty(n)
    op = t <= tm.te
    out[op] = tm.e0 * np.exp(tm.alpha * t[op]) * np.sin(wg * t[op])
    rt = ~op
    out[rt] = -(1.0 / (tm.eps * tm.ta)) * (np.exp(-tm.eps * (t[rt] - tm.te)) - np.exp(-tm.eps * (tm.t0 - tm.te)))
    return out


def lf_source(sr: int, period_samples: int, duration: float, rd: float) -> Tuple[np.ndarray, LFTiming, np.ndarray]:
    """Whole periods of LF derivative; returns the source, its timing and the period starts."""
    t0 = period_samples / sr
    tm = lf_timing(rd, t0)
    one = lf_period(tm, period_samples, sr)
    n_periods = int(duration * sr) // period_samples
    starts = np.arange(n_periods, dtype=np.int64) * period_samples
    return np.tile(one, n_periods), tm, starts


def cascade(x: np.ndarray, sr: int, formants: List[Tuple[float, float]]) -> Tuple[np.ndarray, List[float]]:
    """Klatt two-pole resonators in cascade, unity gain at 0 Hz; skips formants at/above Nyquist."""
    used = []
    y = x
    for f, bw in formants:
        if f >= sr / 2:
            continue
        c = -np.exp(-2 * np.pi * bw / sr)
        b = 2 * np.exp(-np.pi * bw / sr) * np.cos(2 * np.pi * f / sr)
        a = 1.0 - b - c
        y = lfilter([a], [1.0, -b, -c], y)
        used.append(f)
    return y, used


def _formant_list(v: fm.KlattVowel, upper_formants: bool = True) -> List[Tuple[float, float]]:
    """F1-F4 as stated; with `upper_formants`, also F5 up to F10 at F4 + k * interval, bandwidth a
    fraction of frequency, exactly as KlattGrid's "Create KlattGrid from vowel" sets them."""
    base = [(v.f1, v.b1), (v.f2, v.b2), (v.f3, v.b3), (v.f4, v.bandwidth_fraction * v.f4)]
    if not upper_formants:
        return base
    upper = []
    for k in range(1, MAX_ORAL_FORMANTS - 3):
        f = v.f4 + k * v.formant_frequency_interval
        upper.append((f, v.bandwidth_fraction * f))
    return base + upper


def gci_sidecar(sr: int, starts: np.ndarray, tm: LFTiming) -> List[Dict]:
    """One row per glottal closure instant (the main excitation at te in each period)."""
    rows = []
    for i, s in enumerate(starts):
        tg = s / sr + tm.te
        rows.append({"pulse": i, "period_start_sample": int(s), "gci_time_s": float(tg),
                     "gci_sample_nearest": int(round(tg * sr)), "t0_s": float(tm.t0)})
    return rows


def _timing_record(tm: LFTiming, sr: int, period: int) -> Dict:
    return {"engine": "numpy_lf_klatt_cascade", "rd": tm.rd, "ra": tm.ra, "rk": tm.rk, "rg": tm.rg,
            "tp_s": tm.tp, "te_s": tm.te, "ta_s": tm.ta, "open_quotient_te_over_t0": tm.open_quotient,
            "period_samples": period, "f0_exact_hz": sr / period, "jitter_exact": 0.0, "shimmer_exact": 0.0}


def lf_vowel(v: fm.KlattVowel, sr: int, rd: float = MODAL_RD, twin_id: str = "",
             upper_formants: bool = True) -> Tuple[np.ndarray, Dict]:
    """A steady LF vowel with the same targets as a KlattGrid vowel; returns signal and truth.

    `upper_formants=False` reproduces the F1-F4-only cascade of the first release (LF-01)."""
    period = int(round(sr / v.f0))
    src, tm, starts = lf_source(sr, period, v.duration, rd)
    y, used = cascade(src, sr, _formant_list(v, upper_formants))
    y = y / np.max(np.abs(y)) * PEAK
    truth = fm.truth(v, sr)
    truth["formant_method"] = "numpy_lf_klatt_cascade"
    truth["formants_realised_hz"] = used
    truth["cascade_upper_formants"] = bool(upper_formants)
    truth["f0_hz"] = sr / period
    truth.pop("klatt", None)
    truth["lf"] = _timing_record(tm, sr, period)
    if twin_id:
        truth["cross_engine_twin"] = twin_id
    truth["sidecar"] = {"name": "gci", "rows": gci_sidecar(sr, starts, tm)}
    return y, truth


def h1_h2_source_db(rd: float, sr: int = 48000, f0: float = 120.0) -> float:
    """H1-H2 of the LF source alone (flow derivative), from one period's DFT: exact harmonics."""
    period = int(round(sr / f0))
    one = lf_period(lf_timing(rd, period / sr), period, sr)
    mag = np.abs(np.fft.rfft(one))
    return float(20 * np.log10(mag[1] / mag[2]))


def rd_voice(sr: int, rd: float, base: fm.KlattVowel) -> Tuple[np.ndarray, Dict]:
    """The schwa-like vowel at 120 Hz with the source set to a given Rd."""
    y, truth = lf_vowel(base, sr, rd, upper_formants=False)
    truth["h1_h2_source_db"] = h1_h2_source_db(rd, sr, truth["f0_hz"])
    truth["rule"] = "measured H1-H2 (or any open-quotient measure) rises with Rd across the set"
    return y, truth
