"""Steady synthetic vowels with known formant frequencies (Praat KlattGrid, cascade filter).

One property family: a steady vowel whose F1-F4, bandwidths and F0 are set exactly, rendered
natively at the requested rate. Two vowel sets:

  LEGACY_VOWELS      MARE's three original targets (schwa-, open-, close-like), F4 = F3 + 900 Hz.
                     Rendered bit-identically to the frozen legacy generator
                     (tests/test_formants_equivalence.py).
  HILLENBRAND_VOWELS group means of /i/, /a/, /u/, /^/ ("heed", "hod", "who'd", "hud") for
                     men, women and children from Hillenbrand et al. (1995), vowdata.dat,
                     steady-state F0 and F1-F4 (zeros excluded), rounded to 1 Hz.

Rendering ("To Sound (special)..."): voicing on; flutter switched on but the flutter tier is
empty, so none is applied (checked 2026-12-01: Praat jitter on the 120 Hz render 0.04 %, the
point process's own measurement noise). Praat imports lazily; parselmouth is GPL-licensed and
this module is the only one that needs it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

# Exact settings of the legacy native render (Praat 6.1.38 via parselmouth 0.4.7, 31 arguments).
RENDER = dict(
    time_range=(0.0, 0.0),
    scale_peak=True,
    voicing=True,
    flutter=True,
    double_pulsing=True,
    collision_phase=True,
    spectral_tilt=True,
    flow_function="Powers in tiers",
    flow_derivative=True,
    aspiration=True,
    breathiness=True,
    filter_model="Cascade",
    oral_formant_range=(1, 10),
    nasal_formant_range=(1, 1),
    nasal_antiformant_range=(1, 1),
    tracheal_formant_range=(1, 1),
    tracheal_antiformant_range=(1, 1),
    delta_formant_range=(1, 1),
    delta_bandwidth_range=(1, 1),
    frication_formant_range=(1, 6),
    frication_bypass=True,
)

IN_BAND_FRACTION = 0.9  # a formant counts as in band below 90 % of Nyquist


@dataclass(frozen=True)
class KlattVowel:
    name: str
    f0: float
    f1: float
    f2: float
    f3: float
    f4: float
    b1: float = 80.0
    b2: float = 90.0
    b3: float = 100.0
    bandwidth_fraction: float = 0.05  # bandwidth of formants above F3, as a fraction of frequency
    formant_frequency_interval: float = 1100.0  # spacing of formants above F4
    duration: float = 1.0
    source: str = ""


def _legacy(name: str, f1: float, f2: float, f3: float) -> KlattVowel:
    return KlattVowel(name, 120.0, f1, f2, f3, f3 + 900.0, source="MARE original target")


LEGACY_VOWELS: Dict[str, KlattVowel] = {
    "schwa-like": _legacy("schwa-like", 500.0, 1500.0, 2500.0),
    "open-like": _legacy("open-like", 700.0, 1220.0, 2600.0),
    "close-like": _legacy("close-like", 300.0, 2200.0, 2900.0),
}

_H95 = "Hillenbrand et al. (1995) group mean, vowdata.dat steady state"
# (group, vowel): (f0, F1, F2, F3, F4)
_H95_MEANS = {
    ("men", "iy"): (139, 343, 2323, 3001, 3658),
    ("men", "ah"): (127, 756, 1309, 2535, 3684),
    ("men", "uw"): (144, 380, 992, 2355, 3378),
    ("men", "uh"): (129, 621, 1181, 2548, 3564),
    ("women", "iy"): (227, 437, 2761, 3373, 4353),
    ("women", "ah"): (212, 921, 1526, 2832, 4291),
    ("women", "uw"): (236, 460, 1106, 2735, 4116),
    ("women", "uh"): (218, 760, 1416, 2901, 4133),
    ("children", "iy"): (246, 452, 3082, 3702, 4572),
    ("children", "ah"): (231, 992, 1689, 2937, 4279),
    ("children", "uw"): (247, 493, 1404, 2992, 4268),
    ("children", "uh"): (234, 738, 1538, 3126, 4301),
}
HILLENBRAND_VOWELS: Dict[Tuple[str, str], KlattVowel] = {
    k: KlattVowel(f"{k[0]}-{k[1]}", *map(float, v), source=_H95) for k, v in _H95_MEANS.items()
}


def render(
    v: KlattVowel,
    sr: int,
    f0_points: Optional[Sequence[Tuple[float, float]]] = None,
    f2_points: Optional[Sequence[Tuple[float, float]]] = None,
    zero_flutter: bool = False,
) -> np.ndarray:
    """Render natively at `sr`; returns float64 exactly as Praat produced it.

    f0_points / f2_points replace the grid's pitch or F2 tier with these (time, Hz) points.
    zero_flutter writes an explicit flutter point of 0 (the contour voices of validation
    dictionary 4.68 do this); the steady vowels leave the flutter tier empty, which Praat
    also treats as no flutter.
    """
    from parselmouth.praat import call

    grid = call(
        "Create KlattGrid from vowel...",
        v.name.replace("-", "_"),
        v.duration,
        v.f0,
        v.f1,
        v.b1,
        v.f2,
        v.b2,
        v.f3,
        v.b3,
        v.f4,
        v.bandwidth_fraction,
        v.formant_frequency_interval,
    )
    if f0_points is not None:
        call(grid, "Remove pitch points between...", 0.0, v.duration)
        for t, hz in f0_points:
            call(grid, "Add pitch point...", float(t), float(hz))
    if f2_points is not None:
        call(grid, "Remove oral formant frequency points...", 2, 0.0, v.duration)
        for t, hz in f2_points:
            call(grid, "Add oral formant frequency point...", 2, float(t), float(hz))
    if zero_flutter:
        call(grid, "Remove flutter points between...", 0.0, v.duration)
        call(grid, "Add flutter point...", 0.0, 0.0)
    s = RENDER
    snd = call(
        grid,
        "To Sound (special)...",
        s["time_range"][0],
        s["time_range"][1],
        float(sr),
        s["scale_peak"],
        s["voicing"],
        s["flutter"],
        s["double_pulsing"],
        s["collision_phase"],
        s["spectral_tilt"],
        s["flow_function"],
        s["flow_derivative"],
        s["aspiration"],
        s["breathiness"],
        s["filter_model"],
        *s["oral_formant_range"],
        *s["nasal_formant_range"],
        *s["nasal_antiformant_range"],
        *s["tracheal_formant_range"],
        *s["tracheal_antiformant_range"],
        *s["delta_formant_range"],
        *s["delta_bandwidth_range"],
        *s["frication_formant_range"],
        s["frication_bypass"],
    )
    return snd.values[0]


def tolerance(v: KlattVowel) -> Dict:
    """Formant tolerance per spec Part 2 (decided 2026-12-01).

    Men's-range voices (F0 below 165 Hz): +/-60 Hz, Monsen & Engebretson (1983), with the
    paper's cascade-synthesis figures (31 / 40 / 26 Hz) reported alongside. Women and
    children: F0 / 4 (Kent & Vorperian 2018).
    """
    if v.f0 < 165.0:
        return {"tolerance_hz": 60.0, "basis": "Monsen & Engebretson 1983 (mean absolute error, LPC)",
                "cascade_reference_hz": [31.0, 40.0, 26.0], "f0_over_4_hz": v.f0 / 4}
    return {"tolerance_hz": v.f0 / 4, "basis": "F0 / 4, Kent & Vorperian 2018"}


def truth(v: KlattVowel, sr: int) -> Dict:
    nyq = sr / 2
    formants = {"F1": v.f1, "F2": v.f2, "F3": v.f3, "F4": v.f4}
    return {
        "vowel": v.name,
        "source": v.source,
        "f0_hz": v.f0,
        **{f"{k}_hz": f for k, f in formants.items()},
        "bandwidths_hz": [v.b1, v.b2, v.b3],
        "in_band": {k: bool(f < IN_BAND_FRACTION * nyq) for k, f in formants.items()},
        "nyquist_limited": bool(v.f4 >= nyq),
        "formant_method": "praat_klattgrid_cascade_to_sound_special",
        "tolerance": tolerance(v),
        "klatt": {k: val for k, val in asdict(v).items() if k not in ("name", "source")},
    }


# ------------------------------------------------------------------ formant movement (F2 glides)
TIER_STEP_S = 0.001  # tier points every 1 ms, as in validation dictionary 4.68

F2_MOVEMENT = {  # name: (F2 at t = 0, F2 rate in Hz per second); duration 1.6 s
    "f2_steady_1500": (1500.0, 0.0),
    "f2_glide_400hz_s": (1200.0, 400.0),
    "f2_glide_800hz_s": (1000.0, 800.0),
}
F2_MOVEMENT_VOICE = KlattVowel("f2_movement", 120.0, 500.0, 1500.0, 2800.0, 3700.0, duration=1.6,
                               source="validation dictionary 4.68 (F3 2800 Hz, above every F2)")


def tier_times(duration: float) -> np.ndarray:
    return np.arange(0.0, duration + 1e-9, TIER_STEP_S)


def f2_movement_voice(name: str, sr: int) -> Tuple[np.ndarray, Dict]:
    """Steady 120 Hz voice whose F2 moves linearly; truth is the F2 track itself."""
    f2_start, rate = F2_MOVEMENT[name]
    v = F2_MOVEMENT_VOICE
    t = tier_times(v.duration)
    f0_points = [(ti, 120.0 + 0.0 * ti) for ti in t]
    f2_points = [(ti, f2_start + rate * ti) for ti in t]
    sig = render(v, sr, f0_points=f0_points, f2_points=f2_points, zero_flutter=True)
    truth = {
        "f2_track": {"kind": "linear", "start_hz": f2_start, "rate_hz_per_s": rate},
        "f0_hz": 120.0, "F1_hz": v.f1, "F3_hz": v.f3, "F4_hz": v.f4,
        "pass_rule": "ordering: F2 velocity steady < 400 Hz/s < 800 Hz/s",
        "sidecar": {"name": "f2_tier", "rows": [{"time_s": float(a), "f2_hz": float(b)} for a, b in f2_points]},
    }
    return sig, truth
