"""Check of the LF-01 fix: do the corrected LF-source vowels read like their KlattGrid twins?

Known issue LF-01 (docs/DATACARD.md): the v1.0.0 LF-source vowels (group lf_formants) had F1-F4
only, while the KlattGrid vowels they mirror also have formants above F4. v1.0.1 adds them
(kat_speech.lf, upper_formants=True). This script renders, in memory and at the five release
rates, each of the 15 formant targets three ways:

    v1.0.0 LF   lf.lf_vowel(..., upper_formants=False)   the first release
    v1.0.1 LF   lf.lf_vowel(...)                          the fix
    KlattGrid   formants.render(...)                       the twin

and scores Praat's default formant tracker (Burg, 5 formants, 5500 Hz ceiling, 25 ms window)
against the stated truth, F1-F4, using the set's own tolerance. A reading is the median of the
tracker's value at 20 ms steps between 0.3 and 0.7 s. Needs Parselmouth (optional, GPL).

    python lf01_fix_check.py <kat repo src>
"""

import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "src")
import parselmouth  # noqa: E402
from parselmouth.praat import call  # noqa: E402

from kat_speech import formants as fm  # noqa: E402
from kat_speech import lf  # noqa: E402

RATES = (8000, 16000, 22050, 44100, 48000)


def vowels():
    for name, v in fm.LEGACY_VOWELS.items():
        yield f"legacy-{name}", v
    for (group, vowel), v in fm.HILLENBRAND_VOWELS.items():
        yield f"{group}-{vowel}", v


def burg(x, sr):
    f = call(parselmouth.Sound(np.asarray(x, dtype=float), sr), "To Formant (burg)...", 0.0, 5, 5500.0, 0.025, 50.0)
    t = np.arange(0.3, 0.7, 0.02)
    return [np.nanmedian([call(f, "Get value at time...", k, tt, "Hertz", "Linear") for tt in t]) for k in (1, 2, 3, 4)]


def score(x, sr, v):
    tol = fm.tolerance(v)["tolerance_hz"]
    return [bool(np.isfinite(e) and abs(e - t) <= tol) for e, t in zip(burg(x, sr), (v.f1, v.f2, v.f3, v.f4))]


def main():
    hits = defaultdict(lambda: [0, 0])
    byformant = defaultdict(lambda: [0, 0])
    for sr in RATES:
        for _, v in vowels():
            renders = {
                "v1.0.0 LF": lf.lf_vowel(v, sr, upper_formants=False)[0],
                "v1.0.1 LF": lf.lf_vowel(v, sr)[0],
                "KlattGrid twin": fm.render(v, sr),
            }
            for label, x in renders.items():
                for k, ok in enumerate(score(x, sr, v)):
                    hits[(sr, label)][0] += ok
                    hits[(sr, label)][1] += 1
                    if sr >= 16000:
                        byformant[(label, f"F{k + 1}")][0] += ok
                        byformant[(label, f"F{k + 1}")][1] += 1
    print("Praat default formant tracker, share of F1-F4 readings within tolerance (15 vowels x 4 formants per cell)")
    print(f"{'rate':>6}  {'v1.0.0 LF':>10}  {'v1.0.1 LF':>10}  {'KlattGrid twin':>15}")
    for sr in RATES:
        row = [100.0 * hits[(sr, lab)][0] / hits[(sr, lab)][1] for lab in ("v1.0.0 LF", "v1.0.1 LF", "KlattGrid twin")]
        print(f"{sr:>6}  {row[0]:>9.0f}%  {row[1]:>9.0f}%  {row[2]:>14.0f}%")
    print("\nBy formant, rates 16000 Hz and above:")
    print(f"{'':>8}  {'v1.0.0 LF':>10}  {'v1.0.1 LF':>10}  {'KlattGrid twin':>15}")
    for k in ("F1", "F2", "F3", "F4"):
        row = [100.0 * byformant[(lab, k)][0] / byformant[(lab, k)][1] for lab in ("v1.0.0 LF", "v1.0.1 LF", "KlattGrid twin")]
        print(f"{k:>8}  {row[0]:>9.0f}%  {row[1]:>9.0f}%  {row[2]:>14.0f}%")
    print("\nAt 8000 Hz every upper formant is above Nyquist, so v1.0.0 and v1.0.1 audio are identical.")


if __name__ == "__main__":
    main()
