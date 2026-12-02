"""Truth for the perturbation signals, under each tool's own definition.

One job: turn the pulses actually written into a signal (`perturbation.PulseTrain`) into the
value a correct instrument would report. Jitter and shimmer are defined differently by
different tools, so there is one function per definition. Each definition was derived from
the tool's source code, not its documentation (register rule TRUTH_FROM_SOURCE), in the
cross-tool bench audits listed in docs/PROVENANCE.md.

Scope: pulse trains WITHOUT resonators (the instrument test). With resonators, measured
values differ from these for every tool because of formant ringing; that group is
report-only and keeps the same source truth.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from kat_speech.perturbation import PULSE_DECAY_S, PULSE_LENGTH_S, PulseTrain

DISVOICE_HOP_S = 0.02  # RAPT frame step and DisVoice frame hop
DISVOICE_FRAME_S = 0.04  # DisVoice shimmer frame length
DISVOICE_RAPT_OFFSET_S = 0.009  # RAPT's F0 for frame k belongs to about k*20 ms + 9 ms (audit, all files)
EGEMAPS_HOP_S = 0.01  # openSMILE pitch frame step


# ------------------------------------------------------------------------------ Praat (MARE)
def praat_jitter(train: PulseTrain) -> float:
    """Local jitter: mean |T[i+1] - T[i]| / mean T over the integer pulse periods."""
    periods = np.diff(train.indices).astype(float)
    return float(np.mean(np.abs(np.diff(periods))) / periods.mean())


def praat_shimmer(train: PulseTrain) -> float:
    """Local shimmer: mean |A[i+1] - A[i]| / mean A over the pulse amplitudes.

    For amplitudes drawn as 1 + N(0, s) this is about 1.13 s (= 2 / sqrt(pi) x s), so the
    nominal s is not the truth.
    """
    a = train.amplitudes
    return float(np.mean(np.abs(np.diff(a))) / np.mean(a))


# -------------------------------------------------------------------------- eGeMAPS (openSMILE)
def _egemaps_search_bounds(sr: int, f0_nominal: float):
    tf = sr / f0_nominal
    return int(np.floor(0.9 * tf)), int(np.ceil(1.1 * tf))


def _egemaps_frame_values(per_frame):
    """Repeat-last for frames without a period, 3-frame smoothing over non-zero values,
    mean over non-zero frames (openSMILE sma3nz + amean)."""
    out = []
    for k in (0, 1):
        v, last = [], 0.0
        for f in per_frame:
            val = f[k]
            if val is None:
                val = last
            last = val
            v.append(val)
        v = np.array(v)
        sm = []
        for i in range(len(v)):
            if v[i] == 0:
                sm.append(0.0)
                continue
            w = v[max(0, i - 1) : i + 2]
            w = w[w != 0]
            sm.append(w.mean())
        sm = np.array(sm)
        out.append(sm[sm != 0].mean() if (sm != 0).any() else 0.0)
    return out[0], out[1]


def _egemaps_summarise(periods, amps, frame_of, n_frames):
    rows = [dict(jd=0.0, nj=0, T=0.0, n=0, ad=0.0, aa=0.0) for _ in range(n_frames)]
    last = 0.0
    for p, (a0, a1), f in zip(periods, amps, frame_of):
        if f >= n_frames:
            break
        r = rows[f]
        r["T"] += p
        r["n"] += 1
        r["ad"] += abs(a0 - a1)
        r["aa"] += (a0 + a1) / 2
        if last > 0:
            r["jd"] += abs(last - p)
            r["nj"] += 1
        last = p
    per = []
    for r in rows:
        if r["n"] == 0:
            per.append((None, None))
            continue
        j = min(1.0, (r["jd"] / r["nj"]) / (r["T"] / r["n"])) if r["nj"] else 0.0
        s = min(1.0, r["ad"] / r["aa"]) if r["aa"] > 0 else 0.0
        per.append((j, 20 * np.log10(1 + s)))
    return _egemaps_frame_values(per)


def _egemaps_source_rules(train: PulseTrain, f0_nominal: float):
    """openSMILE pitchJitter rules applied to the TRUE periods and amplitudes.

    Source: openSMILE master 055dda5, src/lld/pitchJitter.cpp; eGeMAPSv02 config. Periods
    outside the interior of the +/-10 % search range around the pitch track are skipped;
    shimmer uses consecutive amplitude pairs; values are framed at 10 ms, smoothed over
    non-zero frames and averaged over non-zero frames.
    """
    sr = train.sr
    lo, hi = _egemaps_search_bounds(sr, f0_nominal)
    hop = int(np.ceil(EGEMAPS_HOP_S * sr))
    idx, amp = train.indices, train.amplitudes
    P = np.diff(idx)
    periods, amps, frame_of = [], [], []
    for i, p in enumerate(P[:-1]):  # the last period has no following amplitude window
        if not (lo + 1 <= p <= hi - 2):
            continue
        periods.append(p / sr)
        amps.append((amp[i], amp[i + 1]))
        frame_of.append(idx[i] // hop)
    return _egemaps_summarise(periods, amps, frame_of, int(np.ceil(train.n_samples / hop)))


def egemaps_shimmer_db(train: PulseTrain, f0_nominal: float) -> float:
    """eGeMAPS shimmerLocaldB: 20 log10(1 + sum|dA| / sum pair-mean A) per frame, as framed above."""
    return float(_egemaps_source_rules(train, f0_nominal)[1])


def egemaps_jitter_source_rules(train: PulseTrain, f0_nominal: float) -> float:
    """eGeMAPS jitterLocal under its own skipping and framing rules. REFERENCE ONLY.

    The skip rule depends on the estimator, so this is not an estimator-independent truth;
    the release scores eGeMAPS jitter against praat_jitter (spec Part 2, section 3).
    """
    return float(_egemaps_source_rules(train, f0_nominal)[0])


# ------------------------------------------------------------------------------------ DisVoice
def disvoice_jitter(train: PulseTrain) -> float:
    """DisVoice 'avg Jitter' on an ideal tracker.

    Source: disvoice/phonation (0.1.10). RAPT F0 every 20 ms; frame k's F0 belongs to about
    k*20 ms + 9 ms. Ideal F0 at a frame = 1 / (true period containing that time).
    J[k] = 100 |F0[k+1] - F0[k]| / max F0, last frame 0, mean over frames.
    Model choice (ours): a frame counts as voiced when its time lies between the first and
    last pulse; DisVoice uses RAPT's own voicing, which can drop a frame at either end.
    """
    t = train.indices / train.sr
    periods = np.diff(t)
    n_frames = int(np.ceil(train.n_samples / (DISVOICE_HOP_S * train.sr)))
    times = np.arange(n_frames) * DISVOICE_HOP_S + DISVOICE_RAPT_OFFSET_S
    times = times[(times >= t[0]) & (times < t[-1])]
    if len(times) < 2:
        return float("nan")
    k = np.clip(np.searchsorted(t, times, side="right") - 1, 0, len(periods) - 1)
    f0 = 1.0 / periods[k]
    j = np.zeros(len(f0))
    j[:-1] = 100 * np.abs(np.diff(f0)) / f0.max()
    return float(j.mean())


def pulse_shape_length(sr: int) -> int:
    return int(sr * PULSE_LENGTH_S)


def rendered_peak_offset(sr: int) -> int:
    """Samples by which each pulse peak sits EARLIER in the rendered signal than its index.

    `np.convolve(..., mode="same")` centres the decaying pulse shape, moving its first (peak)
    sample back by (L - 1) // 2.
    """
    return (pulse_shape_length(sr) - 1) // 2


def dc_fraction(train: PulseTrain) -> float:
    """Mean of the rendered signal in pulse-amplitude units (before peak normalisation).

    The pulse trains are all-positive, so they carry a DC offset; tools that remove the mean
    before reading peaks (DisVoice does) see smaller peaks. Computed from the shaped pulses
    exactly as rendered (the centred convolution clips part of the first pulse's shape), so
    it is about 0.4 % below the simple estimate sum(A) x sum(shape) / n used in the audit.
    """
    sr = train.sr
    kern = np.exp(-np.arange(pulse_shape_length(sr)) / (sr * PULSE_DECAY_S))
    raw = np.zeros(train.n_samples)
    raw[train.indices] = train.amplitudes
    return float(np.convolve(raw, kern, mode="same").mean())


def disvoice_shimmer(train: PulseTrain) -> float:
    """DisVoice 'avg Shimmer' (frame-peak shimmer) on the pulses as rendered.

    Source: disvoice/phonation (0.1.10). Mean removed first; frames 40 ms long every 20 ms,
    nF = int(n / 20 ms) - 1; Amp[l] = largest |sample| in frame l; S[l] = 100 |Amp[l+1] - Amp[l]|
    / max Amp, last 0; mean. Peaks sit at index - rendered_peak_offset, reduced by the DC level.
    Every frame treated as voiced (clean pulse trains).
    """
    sr = train.sr
    pos = train.indices - rendered_peak_offset(sr)
    amp = train.amplitudes
    hop, frame = DISVOICE_HOP_S * sr, DISVOICE_FRAME_S * sr
    n_frames = int(train.n_samples / hop) - 1
    peaks = []
    for f in range(n_frames):
        m = (pos >= int(f * hop)) & (pos < int(f * hop + frame))
        peaks.append(amp[m].max() if m.any() else 0.0)
    pk = np.array(peaks) - dc_fraction(train)
    v = np.zeros(len(pk))
    v[:-1] = 100 * np.abs(np.diff(pk)) / pk.max()
    return float(v.mean())


# -------------------------------------------------------------------------------- sidecar rows
def pulse_sidecar(train: PulseTrain) -> List[Dict[str, float]]:
    """One row per pulse: nominal index and time, rendered peak sample, amplitude.

    Lets anyone compute jitter or shimmer under their own definition from the same pulses.
    """
    off = rendered_peak_offset(train.sr)
    return [
        {
            "pulse": i,
            "index": int(ix),
            "time_s": float(ix / train.sr),
            "peak_sample": int(ix - off),
            "amplitude": float(a),
        }
        for i, (ix, a) in enumerate(zip(train.indices, train.amplitudes))
    ]
