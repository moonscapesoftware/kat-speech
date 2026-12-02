"""Channel faults with known extent: clipping, DC offset, G.711 mu-law and A-law coding.

One property family: damage done by the recording or transmission channel, applied to a
fixed base voice (the KlattGrid schwa) so only the fault differs between files.

G.711 coding follows the public-domain Sun Microsystems reference implementation (g711.c),
the same algorithm as CPython's audioop; tests/test_channel_creak.py checks the two agree
for every 16-bit value where audioop is available.

16-bit grid: libsndfile 1.2.2 writes float x as floor(x * 32768), clipped to [-32768, 32767]
(measured 2026-12-02; an exact multiple of 1/32768 is written unchanged). The clipping and
G.711 signals are therefore returned ON that grid, as v / 32768 for 16-bit integers v, so the
float file and the 16-bit file hold the same values and the truth (clipped-sample count, coded
levels) holds for both. The DC-offset signal is not on the grid; its truth is the realised mean,
to one 16-bit step.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

SCALE = 32768  # libsndfile float <-> 16-bit scale
FULL_SCALE = 32767  # largest positive 16-bit value; used as the symmetric clip level

# ------------------------------------------------------------------------------------- G.711
_SEG_UEND = (0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF)
_SEG_AEND = (0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF)


def _search(val: int, table) -> int:
    for i, end in enumerate(table):
        if val <= end:
            return i
    return len(table)


def linear2ulaw(pcm: int) -> int:
    pcm >>= 2
    if pcm < 0:
        pcm, mask = -pcm, 0x7F
    else:
        mask = 0xFF
    pcm = min(pcm, 8159) + 0x21
    seg = _search(pcm, _SEG_UEND)
    if seg >= 8:
        return 0x7F ^ mask
    return ((seg << 4) | ((pcm >> (seg + 1)) & 0xF)) ^ mask


def ulaw2linear(u: int) -> int:
    u = ~u & 0xFF
    t = ((u & 0x0F) << 3) + 0x84
    t <<= (u & 0x70) >> 4
    return (0x84 - t) if (u & 0x80) else (t - 0x84)


def linear2alaw(pcm: int) -> int:
    pcm >>= 3
    if pcm >= 0:
        mask = 0xD5
    else:
        mask = 0x55
        pcm = -pcm - 1
    seg = _search(pcm, _SEG_AEND)
    if seg >= 8:
        return 0x7F ^ mask
    aval = seg << 4
    aval |= ((pcm >> 1) if seg < 2 else (pcm >> seg)) & 0x0F
    return aval ^ mask


def alaw2linear(a: int) -> int:
    a ^= 0x55
    t = (a & 0x0F) << 4
    seg = (a & 0x70) >> 4
    if seg == 0:
        t += 8
    else:
        t += 0x108
        t <<= seg - 1
    return t if (a & 0x80) else -t


def _to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(x, np.float64) * SCALE), -32768, 32767).astype(np.int64)


def g711(x: np.ndarray, law: str) -> Tuple[np.ndarray, Dict]:
    """Encode to 8-bit G.711 and decode back; returns float v / 32768 and the truth record."""
    enc, dec = (linear2ulaw, ulaw2linear) if law == "mu" else (linear2alaw, alaw2linear)
    pcm = _to_int16(x)
    lut = {v: dec(enc(int(v))) for v in np.unique(pcm)}
    out = np.array([lut[v] for v in pcm], dtype=np.int64)
    return (out / SCALE).astype(np.float64), {
        "codec": f"G.711 {'mu' if law == 'mu' else 'A'}-law, 8 bits per sample, decoded to 16-bit",
        "lattice": f"{law}-law", "distinct_levels_used": int(len(np.unique(out))),
        "lattice_present": True,
    }


# ----------------------------------------------------------------------------- clipping and DC
def clip_to_rate(x: np.ndarray, target_rate: float) -> Tuple[np.ndarray, Dict]:
    """Scale so that about target_rate of samples exceed full scale, quantise to the 16-bit
    grid and hard-clip symmetrically at +/-32767 steps."""
    a = np.abs(np.asarray(x, np.float64))
    gain = FULL_SCALE / SCALE / np.quantile(a, 1.0 - target_rate)
    z = np.asarray(x, np.float64) * gain * SCALE
    clipped = np.abs(z) >= FULL_SCALE  # decided before rounding, so rounding cannot add clips
    v = np.where(clipped, np.sign(z) * FULL_SCALE,
                 np.clip(np.round(z), -(FULL_SCALE - 1), FULL_SCALE - 1))
    return v / SCALE, {"gain_applied": float(gain), "clip_level_16bit": FULL_SCALE,
                       "clip_level_float": FULL_SCALE / SCALE, "clip_rate_target": target_rate,
                       "clipping_rate_realised": float(clipped.mean()),
                       "note": "clipped samples sit at +/-32767 in the 16-bit file and +/-32767/32768 in float"}


def add_dc_offset(x: np.ndarray, offset: float) -> Tuple[np.ndarray, Dict]:
    y = np.asarray(x, np.float64) + offset
    return y, {"dc_offset_added": offset, "dc_offset_realised": float(y.mean()),
               "base_mean": float(np.mean(np.asarray(x, np.float64)))}
