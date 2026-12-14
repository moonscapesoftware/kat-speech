"""What the release ships: one SignalSpec per audio file, with its group and role.

This module only describes signals; building them is a call to `spec.build()`, which returns
the signal and its construction record: a PulseTrain for pulse-train families, or a truth
dict for families whose truth is fixed by their parameters (formants). Truth is attached by
`truth_for`. Writing files is the build script's job, not this module's.

Roles:
  scored       has a published or derived tolerance (spec Part 2)
  ordering     pass rule is the order across levels, no numeric tolerance
  report_only  measured and reported, never pass or fail (includes groups whose tolerance
               derivation is still pending)
  null         no valid measurement of voice properties exists in the signal
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, Tuple

import numpy as np

from dataclasses import replace

from kat_speech import channel as ch
from kat_speech import creak as ck
from kat_speech import formants as fm
from kat_speech import high_voice as hv
from kat_speech import invariance as inv
from kat_speech import level as lvl
from kat_speech import lf
from kat_speech import noise_ladder as nz
from kat_speech import nulls as nl
from kat_speech import legacy_catalogue as lc
from kat_speech import spectral_tilt as stl
from kat_speech import spectrum as spc
from kat_speech import perturbation as p
from kat_speech import perturbation_truth as t
from kat_speech import pitch as pt
from kat_speech import tolerances as tol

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


def formant_movement_specs() -> Iterator[SignalSpec]:
    for sr in RATES:
        for name in fm.F2_MOVEMENT:
            yield SignalSpec(
                f"form/f2_movement/sr{sr}/{name}", "formants_f2_movement", "ordering", sr,
                dict(name=name, f2_start=fm.F2_MOVEMENT[name][0], f2_rate=fm.F2_MOVEMENT[name][1]),
                lambda name=name, sr=sr: fm.f2_movement_voice(name, sr),
            )


# ------------------------------------------------------------------------------------- pitch
def pitch_specs() -> Iterator[SignalSpec]:
    """KlattGrid contour voices, legacy pulse glides and steady pulse voices (all scored; the
    pulse groups by derived tolerances, kat_speech.tolerances)."""
    for sr in RATES:
        for name, c in pt.CONTOURS.items():
            yield SignalSpec(
                f"pitch/contour/sr{sr}/{name}", "pitch_contour", "scored", sr,
                dict(name=name, **c.describe()),
                lambda name=name, sr=sr: pt.contour_voice(name, sr),
            )
        for a, b, d in pt.GLIDES:
            yield SignalSpec(
                f"pitch/pulse_glide/sr{sr}/f0_{int(a)}_to_{int(b)}", "pitch_pulse_glide", "scored", sr,
                dict(f0_start=a, f0_end=b, duration=d, slope_hz_per_s=(b - a) / d),
                lambda a=a, b=b, d=d, sr=sr: pt.glide_signal(a, b, d, sr),
            )
        for d in pt.STEADY_DURATIONS:
            yield SignalSpec(
                f"pitch/pulse_steady/sr{sr}/d{d:.1f}s", "pitch_pulse_steady", "scored", sr,
                dict(f0=120.0, duration=d),
                lambda d=d, sr=sr: p.jitter_signal(120.0, d, sr, 0.0, 1),
            )


# ------------------------------------------------------------------------- moved legacy suite
def _suite_build(fn, truth, sr, min_sr, label=None):
    out = fn(sr)
    rec = dict(truth(sr) if callable(truth) else truth, nyquist_limited=sr < min_sr)
    if isinstance(out, tuple):  # decay tails return (signal, end of the voiced part in s)
        out, rec["vad_end_s"] = out
    if label in lc.LEVEL_CHANGES:  # rescaled so the 16-bit copy does not clip (2026-12-02)
        out, gain = lc.rescale(out, lc.LEVEL_CHANGES[label])
        rec["level_change"] = {"target_peak": lc.LEVEL_CHANGES[label], "gain_from_legacy": gain,
                               "reason": "legacy peak at or above full scale; 16-bit copy clipped"}
    return out, rec


def _noise_build(kind, cutoff, sr):
    sig, truth = spc.make_bandlimited_noise(cutoff, 1.0, sr, kind=kind)
    truth["power_centroid_hz"] = spc.power_centroid_hz(sig, sr)
    return sig, truth


def legacy_suite_specs() -> Iterator[SignalSpec]:
    """Legacy suite signals, legacy noise assets and legacy resonator vowels, at every rate."""
    for sr in RATES:
        for family, group, role, label, fn, truth, min_sr in lc.SUITE_ROWS:
            yield SignalSpec(
                f"{family}/{group}/sr{sr}/{label}", group, role, sr, dict(label=label, min_sr=min_sr),
                lambda fn=fn, truth=truth, sr=sr, min_sr=min_sr, label=label: _suite_build(fn, truth, sr, min_sr, label),
            )
        for kind, cutoff in lc.NOISE_ROWS:
            stem = f"noise_{kind}_cutoff-{int(cutoff)}"
            yield SignalSpec(
                f"spec/band_noise/sr{sr}/{stem}", "band_noise", "report_only", sr,
                dict(kind=kind, cutoff_hz=cutoff, carrier_hz=100.0, carrier_frac=0.25),
                lambda kind=kind, cutoff=cutoff, sr=sr: _noise_build(kind, cutoff, sr),
            )
        for f0 in lc.LEGACY_VOWEL_F0S:
            yield SignalSpec(
                f"pert/legacy_resonator_vowels/sr{sr}/f0-{int(f0)}_clean", "legacy_resonator_vowels",
                "report_only", sr, dict(f0=f0, duration=1.0, jitter=0.0, seed=42, resonators=p.LEGACY_RESONATORS),
                lambda f0=f0, sr=sr: p.jitter_signal(f0, 1.0, sr, 0.0, 42, p.LEGACY_RESONATORS),
            )
        for j in lc.LEGACY_VOWEL_JITTERS:
            yield SignalSpec(
                f"pert/legacy_resonator_vowels/sr{sr}/f0-120_jitter-{j}", "legacy_resonator_vowels",
                "report_only", sr, dict(f0=120.0, duration=1.0, jitter=j, seed=42, resonators=p.LEGACY_RESONATORS),
                lambda j=j, sr=sr: p.jitter_signal(120.0, 1.0, sr, j, 42, p.LEGACY_RESONATORS),
            )


# ------------------------------------------------------------------------------ no valid answer
def null_specs() -> Iterator[SignalSpec]:
    for sr in RATES:
        for name, fn in nl.NULLS.items():
            yield SignalSpec(f"null/no_valid_answer/sr{sr}/{name}", "no_valid_answer", "null", sr,
                             dict(name=name), lambda fn=fn, sr=sr: fn(sr))


# ---------------------------------------------------------------------------------- invariance
INVARIANCE_BASES = ("exact_period_120", "klatt_schwa", "shimmer_2pct")
LENGTHS_S = (3.0, 10.0)


def _base(name: str, sr: int, duration: float = None):
    """Reference signal and its truth for an invariance pair."""
    if name == "exact_period_120":
        period = p.nearest_exact_period(sr, 120.0)
        d = 1.0 if duration is None else duration
        train = p.exact_period_pulses(sr, period, d)
        spec = SignalSpec(f"pert/exact_period/sr{sr}/p{period}", "exact_period", "scored", sr,
                          dict(period_samples=period, f0_exact=sr / period, duration=d))
        return p.render(train), truth_for(spec, train), spec.id
    if name == "klatt_schwa":
        v = fm.LEGACY_VOWELS["schwa-like"]
        if duration is not None:
            v = replace(v, duration=duration)
        return fm.render(v, sr), fm.truth(v, sr), f"form/legacy/sr{sr}/schwa-like"
    pick = (f"pert/jitter_pulses/sr{sr}/j0.020/s01" if name == "jitter_2pct"
            else f"pert/shimmer_pulses/sr{sr}/s0.020/s01")
    spec = next(x for x in perturbation_specs() if x.id == pick)
    sig, train = spec.build()
    return sig, truth_for(spec, train), spec.id


def _invariant(name, sr, transform, duration=None):
    sig, truth, ref = _base(name, sr, duration)
    if transform[0] == "gain":
        sig = inv.apply_gain(sig, transform[1])
    elif transform[0] == "dc":
        sig = inv.add_dc(sig, transform[1])
    return sig, {"reference_id": ref, "transform": {"kind": transform[0], "value": transform[1]},
                 "reference_truth": truth,
                 "pass_rule": "reading equals the reference reading within the class tolerance"}


def invariance_specs() -> Iterator[SignalSpec]:
    for sr in RATES:
        for b in INVARIANCE_BASES:
            for g in inv.GAINS_DB:
                yield SignalSpec(f"inv/gain/sr{sr}/{b}_{int(g)}db", "invariance_gain", "scored", sr,
                                 dict(base=b, gain_db=g), lambda b=b, sr=sr, g=g: _invariant(b, sr, ("gain", g)))
            yield SignalSpec(f"inv/dc/sr{sr}/{b}_dc{inv.DC_OFFSET}", "invariance_dc", "scored", sr,
                             dict(base=b, dc_offset=inv.DC_OFFSET),
                             lambda b=b, sr=sr: _invariant(b, sr, ("dc", inv.DC_OFFSET)))
        for b in ("exact_period_120", "klatt_schwa"):  # deterministic: same truth at any length
            for d in LENGTHS_S:
                yield SignalSpec(f"inv/length/sr{sr}/{b}_{int(d)}s", "invariance_length", "scored", sr,
                                 dict(base=b, duration=d),
                                 lambda b=b, sr=sr, d=d: _invariant(b, sr, ("length", d), duration=d))


# ------------------------------------------------------------------------------ channel faults
CLIP_RATES = (0.001, 0.01, 0.05)
DC_OFFSETS = (0.01, 0.05, 0.1)


def _schwa(sr):
    return fm.render(fm.LEGACY_VOWELS["schwa-like"], sr)


def _with_base(fn, sr, *args):
    y, truth = fn(_schwa(sr), *args)
    truth["base"] = f"form/legacy/sr{sr}/schwa-like"
    return y, truth


def channel_specs() -> Iterator[SignalSpec]:
    for sr in RATES:
        for r in CLIP_RATES:
            yield SignalSpec(f"chan/clipping/sr{sr}/rate{r}", "clipping", "scored", sr, dict(clip_rate_target=r),
                             lambda sr=sr, r=r: _with_base(ch.clip_to_rate, sr, r))
        for o in DC_OFFSETS:
            yield SignalSpec(f"chan/dc_offset/sr{sr}/dc{o}", "dc_offset", "scored", sr, dict(dc_offset=o),
                             lambda sr=sr, o=o: _with_base(ch.add_dc_offset, sr, o))
        for law in ("mu", "a"):
            yield SignalSpec(f"chan/g711/sr{sr}/{law}law", "codec_lattice", "ordering", sr, dict(law=law),
                             lambda sr=sr, law=law: _with_base(ch.g711, sr, law))
        yield SignalSpec(f"chan/g711/sr{sr}/uncoded", "codec_lattice", "ordering", sr, dict(law=None),
                         lambda sr=sr: (np.round(_schwa(sr) * ch.SCALE) / ch.SCALE,
                                        {"lattice_present": False, "base": f"form/legacy/sr{sr}/schwa-like",
                                         "note": "the same voice as plain 16-bit PCM"}))


# ------------------------------------------------------------------------------------- creak
def creak_specs() -> Iterator[SignalSpec]:
    for sr in RATES:
        for f0 in ck.STEADY_F0S:
            yield SignalSpec(f"creak/steady/sr{sr}/f0-{int(f0)}", "creak_steady", "scored", sr,
                             dict(f0=f0, f0_exact=sr / p.nearest_exact_period(sr, f0), duration=1.0),
                             lambda sr=sr, f0=f0: ck.steady_creak(sr, f0))
        for spread in ck.IRREGULAR_SPREADS:
            for seed in ck.IRREGULAR_SEEDS:
                yield SignalSpec(f"creak/irregular/sr{sr}/spread{spread}/s{seed:02d}", "creak_irregular",
                                 "report_only", sr, dict(f0=60.0, spread=spread, seed=seed),
                                 lambda sr=sr, spread=spread, seed=seed: ck.irregular_creak(sr, spread, seed))
        for name in ck.DOUBLED:
            yield SignalSpec(f"creak/doubled/sr{sr}/{name}", "creak_doubled", "report_only", sr,
                             dict(name=name, f0=70.0), lambda sr=sr, name=name: ck.doubled_creak(sr, name))


# ------------------------------------------------------------- second engine (no Praat): LF
def lf_specs() -> Iterator[SignalSpec]:
    """LF-source vowels with the same targets as the KlattGrid vowels (cross-engine twins), and
    the schwa-like vowel across five Rd values for the voice-quality ordering."""
    for sr in RATES:
        for name, v in fm.LEGACY_VOWELS.items():
            twin = f"form/legacy/sr{sr}/{name}"
            yield SignalSpec(f"lf/legacy/sr{sr}/{name}", "lf_formants", "scored", sr,
                             dict(vowel=name, f0=v.f0, rd=lf.MODAL_RD, formants=[v.f1, v.f2, v.f3, v.f4]),
                             lambda v=v, sr=sr, twin=twin: lf.lf_vowel(v, sr, twin_id=twin))
        for (group, vowel), v in fm.HILLENBRAND_VOWELS.items():
            twin = f"form/hillenbrand/sr{sr}/{group}-{vowel}"
            yield SignalSpec(f"lf/hillenbrand/sr{sr}/{group}-{vowel}", "lf_formants", "scored", sr,
                             dict(voice=group, vowel=vowel, f0=v.f0, rd=lf.MODAL_RD,
                                  formants=[v.f1, v.f2, v.f3, v.f4]),
                             lambda v=v, sr=sr, twin=twin: lf.lf_vowel(v, sr, twin_id=twin))
        base = fm.LEGACY_VOWELS["schwa-like"]
        for rd in lf.RD_LEVELS:
            yield SignalSpec(f"lf/rd/sr{sr}/rd{rd}", "lf_voice_quality", "ordering", sr, dict(rd=rd, f0=base.f0),
                             lambda sr=sr, rd=rd: lf.rd_voice(sr, rd, base))


# ------------------------------------------------------------------- high voices (2026-12-14)
def high_voice_specs() -> Iterator[SignalSpec]:
    """The pitch, jitter, shimmer and formant tests at F0 300, 400 and 500 Hz (kat_speech.high_voice)."""
    for sr in RATES:
        for f0 in hv.HIGH_F0S:
            period = p.nearest_exact_period(sr, f0)
            yield SignalSpec(
                f"high/pitch/sr{sr}/f0-{int(f0)}", "pitch_high", "scored", sr,
                dict(f0=f0, period_samples=period, f0_exact=sr / period, duration=1.0),
                lambda sr=sr, period=period: _rendered(p.exact_period_pulses(sr, period, 1.0)),
            )
            for lv in PERTURBATION_LEVELS:
                role = "scored" if lv > 0 else "report_only"
                for seed in hv.HIGH_SEEDS:
                    yield SignalSpec(
                        f"high/jitter/sr{sr}/f0-{int(f0)}_j{_lv(lv)}/s{seed:02d}", "jitter_high", role, sr,
                        dict(f0=f0, duration=1.0, jitter=lv, seed=seed),
                        lambda sr=sr, f0=f0, lv=lv, seed=seed: p.jitter_signal(f0, 1.0, sr, lv, seed),
                    )
                    yield SignalSpec(
                        f"high/shimmer/sr{sr}/f0-{int(f0)}_s{_lv(lv)}/s{seed:02d}", "shimmer_high", role, sr,
                        dict(f0=f0, duration=2.0, shimmer=lv, seed=seed),
                        lambda sr=sr, f0=f0, lv=lv, seed=seed: p.shimmer_signal(f0, 2.0, sr, lv, seed),
                    )
        for (vowel, f0), v in hv.high_vowels().items():
            yield SignalSpec(
                f"high/formants/sr{sr}/{vowel}-f0-{int(f0)}", "formants_high", "scored", sr,
                dict(voice="children", vowel=vowel, f0=f0, formants=[v.f1, v.f2, v.f3, v.f4]),
                lambda v=v, sr=sr: (fm.render(v, sr), fm.truth(v, sr)),
            )


# --------------------------------------------------------------- noise ladder (2026-12-14)
NOISE_BASES = ("exact_period_120", "klatt_schwa", "jitter_2pct", "shimmer_2pct")


def _noisy(name, sr, snr, seed):
    sig, truth, ref = _base(name, sr)
    y, rec = nz.add_white_noise(sig, snr, seed)
    return y, {"reference_id": ref, "reference_truth": truth, "noise": rec,
               "reading": "report the change from the reference reading; no pass mark"}


def noise_specs() -> Iterator[SignalSpec]:
    for sr in RATES:
        for i, b in enumerate(NOISE_BASES):
            for snr in nz.SNRS_DB:
                seed = 7000 + 100 * i + int(snr)
                yield SignalSpec(f"noise/snr/sr{sr}/{b}_snr{int(snr)}", "noise_snr", "report_only", sr,
                                 dict(base=b, snr_db=snr, seed=seed),
                                 lambda b=b, sr=sr, snr=snr, seed=seed: _noisy(b, sr, snr, seed))


# ----------------------------------------------------------------- level steps (2026-12-14)
def _level(sr, k):
    sig, rec = lvl.step(_schwa(sr), k)
    rec.update(base=f"form/legacy/sr{sr}/schwa-like",
               pass_rule="power-based level: step to the previous file 20 log10 2 dB; compressive loudness: order")
    return sig, rec


def level_specs() -> Iterator[SignalSpec]:
    for sr in RATES:
        for k in range(lvl.N_STEPS):
            yield SignalSpec(f"level/steps/sr{sr}/step{k}", "level_steps", "scored", sr,
                             dict(step=k, top_rms_dbfs=lvl.TOP_RMS_DBFS),
                             lambda sr=sr, k=k: _level(sr, k))


# ---------------------------------------------------------------- spectral tilt (2026-12-14)
def tilt_specs() -> Iterator[SignalSpec]:
    for sr in RATES:
        for tilt in stl.TILTS_DB_PER_OCT:
            yield SignalSpec(f"spec/tilt/sr{sr}/tilt{int(tilt)}", "spectral_tilt", "ordering", sr,
                             dict(f0=stl.F0, tilt_db_per_octave=tilt),
                             lambda sr=sr, tilt=tilt: stl.tilt_signal(sr, tilt))


def all_specs() -> Iterator[SignalSpec]:
    yield from perturbation_specs()
    yield from formant_specs()
    yield from formant_movement_specs()
    yield from pitch_specs()
    yield from legacy_suite_specs()
    yield from null_specs()
    yield from invariance_specs()
    yield from channel_specs()
    yield from creak_specs()
    yield from lf_specs()
    yield from high_voice_specs()
    yield from noise_specs()
    yield from level_specs()
    yield from tilt_specs()


# ------------------------------------------------------------------------------------- truth
def truth_for(spec: SignalSpec, record) -> Dict:
    """Truth for any signal. Formant records already are their truth. For pulse trains: truth
    under every definition from the pulses that built it; for vocal-tract and leakage groups
    this is still the source truth and measured values are expected to differ (report-only).
    """
    if isinstance(record, dict):
        return {k: v for k, v in record.items() if k != "sidecar"}
    train = record
    if spec.group in ("exact_period", "pitch_high"):
        f0n = spec.params["f0_exact"]
    elif spec.group in ("pitch_pulse_glide", "pitch_pulse_steady", "legacy_resonator_vowels",
                        "creak_steady", "creak_irregular", "creak_doubled", "jitter_high", "shimmer_high"):
        f0n = spec.params.get("f0", spec.params.get("f0_start", 120.0))
    else:
        f0n = 120.0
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
    if spec.group in ("exact_period", "pitch_high"):
        out["f0_exact_hz"] = spec.params["f0_exact"]
    if spec.group == "pitch_pulse_glide":
        prm = spec.params
        out["slope_hz_per_s"] = prm["slope_hz_per_s"]
        out["tolerance"] = {"slope_hz_per_s": tol.slope_tolerance(prm["f0_start"], prm["f0_end"],
                                                                   prm["duration"], spec.sr),
                            "basis": "derivation (kat_speech.tolerances.slope_tolerance)"}
    if spec.group == "creak_steady":
        out["f0_exact_hz"] = spec.params["f0_exact"]
        out["note"] = "a tracker whose pitch floor is above this F0 is expected to fail; that is the test"
    if spec.group == "creak_doubled":
        out.update(ck.doubled_truth(train))
    if spec.group == "pitch_pulse_steady":
        out["duration_s"] = spec.params["duration"]
        out["tolerance"] = {"voiced_frames": "within voiced_frames_range(D, hop, window) for the tool's settings",
                            "basis": "derivation (kat_speech.tolerances.voiced_frames_range)"}
    return out
