"""What the release ships: one SignalSpec per audio file, with its group and role.

This module only describes signals; building them is a call to `spec.build()`, which returns
the signal and its construction record: a PulseTrain for pulse-train families, or a truth
dict for families whose truth is fixed by their parameters (formants). Truth is attached by
`truth_for`. Writing files is the build script's job, not this module's.

Roles:
  scored       has a published or derived tolerance (spec Part 2)
  report_only  measured and reported, never pass or fail
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, Tuple

import numpy as np

from calset import formants as fm
from calset import perturbation as p
from calset import perturbation_truth as t

RATES = (8000, 16000, 22050, 44100, 48000)
SEEDS = tuple(range(1, 11))  # 10 seeds per stochastic cell
PERTURBATION_LEVELS = (0.0, 0.005, 0.02, 0.05)  # Titze (1995): measures < ~5 % are reliable
EXACT_F0S = (100.0, 120.0, 150.0, 220.0)


@dataclass(frozen=True)
class SignalSpec:
    id: str
    group: str
    role: str
    sr: int
    params: Dict = field(default_factory=dict)
    builder: Callable[[], Tuple[np.ndarray, p.PulseTrain]] = field(default=None, compare=False, repr=False)

    def build(self) -> Tuple[np.ndarray, object]:
        return self.builder()

    @property
    def family(self) -> str:
        return self.id.split("/")[0]


def _lv(x: float) -> str:
    return f"{x:.3f}"


# ------------------------------------------------------------------------------- perturbation
def perturbation_specs() -> Iterator[SignalSpec]:
    """Jitter and shimmer instrument tests, their vocal-tract counterparts, the leakage group
    and the exact-period F0 group, at every rate."""
    for sr in RATES:
        for lv in PERTURBATION_LEVELS:
            for seed in SEEDS:
                role = "scored" if lv > 0 else "report_only"
                yield SignalSpec(
                    f"pert/jitter_pulses/sr{sr}/j{_lv(lv)}/s{seed:02d}", "jitter_pulses", role, sr,
                    dict(f0=120.0, duration=1.0, jitter=lv, seed=seed),
                    lambda sr=sr, lv=lv, seed=seed: p.jitter_signal(120.0, 1.0, sr, lv, seed),
                )
                yield SignalSpec(
                    f"pert/jitter_vocal_tract/sr{sr}/j{_lv(lv)}/s{seed:02d}", "jitter_vocal_tract",
                    "report_only", sr, dict(f0=120.0, duration=1.0, jitter=lv, seed=seed,
                                            resonators=p.LEGACY_RESONATORS),
                    lambda sr=sr, lv=lv, seed=seed: p.jitter_signal(120.0, 1.0, sr, lv, seed,
                                                                    p.LEGACY_RESONATORS),
                )
                yield SignalSpec(
                    f"pert/shimmer_pulses/sr{sr}/s{_lv(lv)}/s{seed:02d}", "shimmer_pulses", role, sr,
                    dict(f0=120.0, duration=2.0, shimmer=lv, seed=seed),
                    lambda sr=sr, lv=lv, seed=seed: p.shimmer_signal(120.0, 2.0, sr, lv, seed),
                )
                yield SignalSpec(
                    f"pert/shimmer_vocal_tract/sr{sr}/s{_lv(lv)}/s{seed:02d}", "shimmer_vocal_tract",
                    "report_only", sr, dict(f0=120.0, duration=2.0, shimmer=lv, seed=seed,
                                            resonators=p.LEGACY_RESONATORS),
                    lambda sr=sr, lv=lv, seed=seed: p.shimmer_signal(120.0, 2.0, sr, lv, seed,
                                                                     p.LEGACY_RESONATORS),
                )
        yield from _leakage_specs(sr)
        for f0 in EXACT_F0S:
            period = p.nearest_exact_period(sr, f0)
            yield SignalSpec(
                f"pert/exact_period/sr{sr}/p{period}", "exact_period", "scored", sr,
                dict(period_samples=period, f0_exact=sr / period, duration=1.0),
                lambda sr=sr, period=period: _rendered(p.exact_period_pulses(sr, period, 1.0)),
            )


def _rendered(train, resonators=()):
    return p.render(train, resonators), train


def _leakage_specs(sr: int) -> Iterator[SignalSpec]:
    """True shimmer 0: constant-amplitude pulses on an exact grid, the 1/f0 rounding grid, and
    the rounding grid with jitter; with and without resonators. Shows period variation leaking
    into measured shimmer (validation dictionary 4.13). Report-only."""
    period = p.nearest_exact_period(sr, 120.0)
    grids = [("exact", None, lambda sr=sr, period=period: p.exact_period_pulses(sr, period, 2.0))]
    grids.append(("rounding", None, lambda sr=sr: p.jittered_pulses(120.0, 2.0, sr, 0.0, 1)))
    for lv in (0.005, 0.02, 0.05):
        for seed in SEEDS:
            grids.append((f"jitter{_lv(lv)}", seed,
                          lambda sr=sr, lv=lv, seed=seed: p.jittered_pulses(120.0, 2.0, sr, lv, seed)))
    for name, seed, make in grids:
        for tract, res in (("pulses", ()), ("vocal_tract", p.LEGACY_RESONATORS)):
            suffix = f"/s{seed:02d}" if seed is not None else ""
            yield SignalSpec(
                f"pert/leakage_{tract}/sr{sr}/{name}{suffix}", f"leakage_{tract}", "report_only", sr,
                dict(grid=name, seed=seed, duration=2.0, true_shimmer=0.0, resonators=res or None),
                lambda make=make, res=res: _rendered(p.constant_amplitude(make()), res),
            )


# ---------------------------------------------------------------------------------- formants
def formant_specs() -> Iterator[SignalSpec]:
    """KlattGrid steady vowels: MARE's three legacy targets and the twelve Hillenbrand group
    means, at every rate. Formants above 90 % of Nyquist are flagged in truth, not dropped."""
    for sr in RATES:
        for name, v in fm.LEGACY_VOWELS.items():
            yield SignalSpec(
                f"form/legacy/sr{sr}/{name}", "formants_legacy", "scored", sr,
                dict(vowel=name, f0=v.f0, formants=[v.f1, v.f2, v.f3, v.f4]),
                lambda v=v, sr=sr: (fm.render(v, sr), fm.truth(v, sr)),
            )
        for (group, vowel), v in fm.HILLENBRAND_VOWELS.items():
            yield SignalSpec(
                f"form/hillenbrand/sr{sr}/{group}-{vowel}", "formants_hillenbrand", "scored", sr,
                dict(voice=group, vowel=vowel, f0=v.f0, formants=[v.f1, v.f2, v.f3, v.f4]),
                lambda v=v, sr=sr: (fm.render(v, sr), fm.truth(v, sr)),
            )


def all_specs() -> Iterator[SignalSpec]:
    yield from perturbation_specs()
    yield from formant_specs()


# ------------------------------------------------------------------------------------- truth
def truth_for(spec: SignalSpec, record) -> Dict:
    """Truth for any signal. Formant records already are their truth. For pulse trains: truth
    under every definition from the pulses that built it; for vocal-tract and leakage groups
    this is still the source truth and measured values are expected to differ (report-only).
    """
    if isinstance(record, dict):
        return record
    train = record
    f0n = 120.0 if spec.group != "exact_period" else spec.params["f0_exact"]
    out = {
        **p.period_truth(train),
        "praat_jitter": t.praat_jitter(train),
        "praat_shimmer": t.praat_shimmer(train),
        "egemaps_shimmer_db": t.egemaps_shimmer_db(train, f0n),
        "disvoice_jitter": t.disvoice_jitter(train),
        "disvoice_shimmer": t.disvoice_shimmer(train),
        "dc_fraction": t.dc_fraction(train),
        "rendered_peak_offset_samples": t.rendered_peak_offset(train.sr),
    }
    if spec.group == "exact_period":
        out["f0_exact_hz"] = spec.params["f0_exact"]
    return out
