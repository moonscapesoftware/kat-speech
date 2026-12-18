"""Check of the KAT-Speech v1.0.0 LF-source vowels (group lf_formants), independent of the benchmark.

Question: are the LF vowels' realised formants the stated targets, and if so why do LPC trackers
misread them? Hypothesis: the LF cascade has only F1-F4, while the KlattGrid twin also has formants
above F4 (every formant_frequency_interval Hz), so an LPC fit that expects ~5 formants below
5.5 kHz places a spurious pole and renumbers the formants.

    python lf_check.py <kat repo src> <KAT-Speech v1.0.0 set>

1. Regenerate each 16 kHz legacy LF vowel and confirm it matches the shipped float file.
2. Peaks of the cascade's own frequency response (the realised resonances).
3. Peaks of the rendered signal's spectral envelope (harmonic amplitudes over one period).
4. Praat Burg formants (the benchmark adapter's settings) on: the shipped LF vowel, its KlattGrid
   twin, and the LF vowel with KlattGrid's upper formants added to the cascade.
"""

import sys

import numpy as np
import parselmouth
import soundfile as sf
from scipy.signal import find_peaks, freqz

sys.path.insert(0, sys.argv[1])
from kat_speech import formants as fm  # noqa: E402
from kat_speech import lf  # noqa: E402

SET = sys.argv[2]
SR = 16000


def praat_formants(y, sr):
    snd = parselmouth.Sound(np.asarray(y, np.float64), sr)
    pitch = snd.to_pitch()
    f0 = pitch.selected_array["frequency"]
    times = pitch.xs()[f0 > 0]
    fmt = snd.to_formant_burg()
    out = []
    for k in (1, 2, 3, 4):
        v = np.array([fmt.get_value_at_time(k, t) for t in times])
        v = v[np.isfinite(v)]
        out.append(round(float(v.mean()), 1) if v.size else None)
    return out


def cascade_peaks(formants, sr):
    w = np.linspace(0, np.pi, 8192)
    h = np.ones_like(w, dtype=complex)
    for f, bw in formants:
        if f >= sr / 2:
            continue
        c = -np.exp(-2 * np.pi * bw / sr)
        b = 2 * np.exp(-np.pi * bw / sr) * np.cos(2 * np.pi * f / sr)
        _, hk = freqz([1.0 - b - c], [1.0, -b, -c], worN=w)
        h *= hk
    mag = 20 * np.log10(np.abs(h))
    idx, _ = find_peaks(mag)
    return [round(float(w[i] / np.pi * sr / 2), 1) for i in idx]


def envelope_peaks(y, sr, period):
    seg = y[len(y) // 2: len(y) // 2 + period]
    mag = np.abs(np.fft.rfft(seg))
    f = np.fft.rfftfreq(period, 1 / sr)
    db = 20 * np.log10(mag + 1e-12)
    idx, _ = find_peaks(db)
    return [round(float(f[i]), 1) for i in idx if f[i] < 4000]


for name, v in fm.LEGACY_VOWELS.items():
    y, truth = lf.lf_vowel(v, SR)
    shipped, sr = sf.read(f"{SET}/native/lf/legacy/sr{SR}/{name}_32bitfloat.wav")
    same = sr == SR and len(shipped) == len(y) and np.max(np.abs(shipped - y)) < 1e-6
    flist = lf._formant_list(v)
    upper = [(v.f4 + k * v.formant_frequency_interval, v.bandwidth_fraction * (v.f4 + k * v.formant_frequency_interval))
             for k in (1, 2, 3)]
    y_up, _ = lf.cascade(lf.lf_source(SR, int(round(SR / v.f0)), v.duration, 1.0)[0], SR, flist + upper)
    y_up = y_up / np.max(np.abs(y_up)) * lf.PEAK
    twin, _ = sf.read(f"{SET}/native/form/legacy/sr{SR}/{name}_32bitfloat.wav")
    print(f"== {name}: targets {[v.f1, v.f2, v.f3, v.f4]}")
    print(f"   regenerated == shipped: {same}")
    print(f"   cascade response peaks (F1-F4 only): {cascade_peaks(flist, SR)}")
    print(f"   harmonic envelope peaks < 4 kHz:     {envelope_peaks(y, SR, int(round(SR / v.f0)))}")
    print(f"   Praat Burg, shipped LF vowel:        {praat_formants(y, SR)}")
    print(f"   Praat Burg, KlattGrid twin:          {praat_formants(twin, SR)}")
    print(f"   Praat Burg, LF + upper formants:     {praat_formants(y_up, SR)}  (added {[round(u[0]) for u in upper]})")
