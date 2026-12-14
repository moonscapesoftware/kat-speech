"""High voices: the pitch, jitter, shimmer and formant tests at F0 300, 400 and 500 Hz.

The rest of the set tops out near 250 Hz (the Hillenbrand children's means). Children, many
women and raised voices sit above that, and it is where pitch trackers are known to struggle.
Same generators and the same truth as the 120 Hz groups; only F0 changes.

  pitch_high       exact-period pulse trains (F0 = sr / whole-sample period)
  jitter_high      jittered pulse trains, levels 0 / 0.5 / 2 / 5 %, 3 seeds
  shimmer_high     shimmered pulse trains, same levels and seeds
  formants_high    KlattGrid vowels with the Hillenbrand children's iy, ah, uw formants at each F0

Formant tolerance at these F0s is F0 / 4 (kat_speech.formants.tolerance, Kent & Vorperian 2018).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Tuple

from kat_speech import formants as fm

HIGH_F0S = (300.0, 400.0, 500.0)
HIGH_SEEDS = (1, 2, 3)
HIGH_VOWELS = ("iy", "ah", "uw")


def high_vowel(vowel: str, f0: float) -> fm.KlattVowel:
    """The Hillenbrand children's mean for `vowel`, at F0 `f0` instead of the group mean."""
    base = fm.HILLENBRAND_VOWELS[("children", vowel)]
    return replace(base, name=f"children-{vowel}-f0{int(f0)}", f0=float(f0),
                   source=base.source + f"; F0 set to {int(f0)} Hz (high-voice group)")


def high_vowels() -> Dict[Tuple[str, float], fm.KlattVowel]:
    return {(v, f0): high_vowel(v, f0) for v in HIGH_VOWELS for f0 in HIGH_F0S}
