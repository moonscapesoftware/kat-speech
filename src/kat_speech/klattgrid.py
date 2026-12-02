# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Christopher Kleingertner (Moonscape Software)
"""Praat KlattGrid rendering: the only KAT-Speech code that calls Praat (through Parselmouth).

Licensed GPL-3.0-or-later because it drives Praat, which Parselmouth (GPL-3.0-or-later)
exposes; the rest of KAT-Speech is MIT and runs without this module (see LICENSE). Parselmouth
is a user-installed requirement and is never bundled.

Moved verbatim from kat_speech.formants on 2026-12-01; tests/test_formants_equivalence.py
checks the renders stay bit-identical to the frozen legacy generator.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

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


def render(
    v: "KlattVowel",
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
    try:
        from parselmouth.praat import call
    except ImportError as exc:  # optional, GPL-3.0-or-later dependency
        raise ImportError(
            "KlattGrid signals need Parselmouth, an optional GPL-3.0-or-later dependency: "
            "pip install kat-speech[praat]"
        ) from exc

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
