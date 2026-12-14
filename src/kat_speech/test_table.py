"""The test table: one row per signal group, generated from the catalogue and the register.

Nothing here is typed by hand. Counts, rates and roles come from `kat_speech.catalogue`; the pass
rule, its basis and its source come from `release_tolerances_v1.toml`. tests/test_test_table.py
fails if the committed docs/TEST_TABLE.md or docs/test_table.csv differ from what this module
generates, so the table cannot drift from the code.

  python -m kat_speech.test_table            rewrite docs/TEST_TABLE.md and docs/test_table.csv
"""

from __future__ import annotations

import csv
import io
import sys
import tomllib
from collections import defaultdict
from importlib.resources import files
from pathlib import Path
from typing import Dict, List

from kat_speech import catalogue as c

ROLE_ORDER = {"scored": 0, "ordering": 1, "null": 2, "report_only": 3, "reference": 4}
COLUMNS = ["family", "group", "role", "signals", "rates_hz", "pass_rule", "basis", "source", "tool_inputs"]

# Human-tier groups live outside the synthetic catalogue (their builders need corpus files).
HUMAN_ROWS = [
    {"family": "human", "group": "speech_ratio_real", "role": "scored", "signals": 5, "rates_hz": "48000",
     "module": "kat_speech.human.vctk"},
    {"family": "human", "group": "gaps_real", "role": "scored", "signals": 8, "rates_hz": "48000",
     "module": "kat_speech.human.vctk_gaps"},
    {"family": "human", "group": "gaps_real_short", "role": "report_only", "signals": 8, "rates_hz": "48000",
     "module": "kat_speech.human.vctk_gaps",
     "pass_rule": "report which inserted gaps of 0.05, 0.08, 0.1 and 0.15 s are found and their edge errors; no pass mark",
     "basis": "report_only",
     "source": "detectors bridge silences under about 0.2 s on purpose (Heldner and Edlund 2010: under 180 ms, so stop closures are not pauses)"},
    {"family": "human", "group": "gaps_real_background", "role": "report_only", "signals": 20, "rates_hz": "48000",
     "module": "kat_speech.human.vctk_gaps",
     "pass_rule": "report gap recovery with white noise 40, 30, 26, 20 and 12 dB below the loudest 10 ms frame; no pass mark",
     "basis": "report_only",
     "source": "shows the background level at which each tool stops finding pauses"},
    {"family": "human", "group": "lead_silence_real", "role": "scored", "signals": 12, "rates_hz": "48000",
     "module": "kat_speech.human.vctk_gaps"},
    {"family": "human", "group": "ptdb_tug_f0", "role": "report_only", "signals": 40, "rates_hz": "48000",
     "module": "kat_speech.human.ptdb",
     "pass_rule": "report GPE, FPE and VDE against the laryngograph reference; no pass mark",
     "basis": "report_only", "source": "metrics as defined in the pitch-tracking literature; reference is RAPT on the laryngograph"},
    {"family": "human", "group": "hillenbrand_formants", "role": "reference", "signals": 1668, "rates_hz": "16000",
     "module": "kat_speech.human.hillenbrand (fetch only)",
     "pass_rule": "report F1-F3 error against the hand-checked values beside human labeller agreement 55 / 69 / 84 Hz",
     "basis": "literature (ceiling, not a pass mark)", "source": "Deng et al. (2006), read in source"},
]


# Where the register gives no source, the basis itself says where the rule comes from.
DEFAULT_SOURCE = {
    "derivation": "derived for the release (kat_speech.tolerances; spec Part 2), written before any tool is scored",
    "ordering": "construction order; pass rule (spec Part 2): strict order across all levels",
    "null_rule": "spec Part 2, decision 4: any numeric output for an invalid measure fails",
}


def register() -> Dict[str, Dict]:
    text = files("kat_speech").joinpath("release_tolerances_v1.toml").read_text(encoding="utf-8")
    return tomllib.loads(text)["groups"]


def rows() -> List[Dict[str, str]]:
    reg = register()
    agg: Dict[str, Dict] = {}
    rates = defaultdict(set)
    for s in c.all_specs():
        a = agg.setdefault(s.group, {"family": s.family, "group": s.group, "roles": set(), "signals": 0})
        a["roles"].add(s.role)
        a["signals"] += 1
        rates[s.group].add(s.sr)
    out = []
    for g, a in agg.items():
        entry = reg.get(g, {})
        role = "/".join(sorted(a["roles"], key=ROLE_ORDER.get))
        out.append({
            "family": a["family"], "group": g, "role": role, "signals": str(a["signals"]),
            "rates_hz": " ".join(str(r) for r in sorted(rates[g])),
            "pass_rule": entry.get("value", "measured and reported; no pass or fail"),
            "basis": entry.get("basis", "report_only"),
            "source": entry.get("source") or DEFAULT_SOURCE.get(entry.get("basis", ""), ""),
            "tool_inputs": ", ".join(entry.get("tool_inputs", [])),
        })
    for h in HUMAN_ROWS:
        entry = reg.get(h["group"], {})
        out.append({
            "family": h["family"], "group": h["group"], "role": h["role"], "signals": str(h["signals"]),
            "rates_hz": h["rates_hz"],
            "pass_rule": h.get("pass_rule", entry.get("value", "")),
            "basis": h.get("basis", entry.get("basis", "")),
            "source": h.get("source", entry.get("source", "")) + f" [{h['module']}]",
            "tool_inputs": ", ".join(entry.get("tool_inputs", [])),
        })
    out.sort(key=lambda r: (ROLE_ORDER.get(r["role"].split("/")[0], 9), r["family"], r["group"]))
    return out


def to_csv(rs: List[Dict[str, str]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rs)
    return buf.getvalue()


def _cell(x: str) -> str:
    return x.replace("|", "\\|").replace("\n", " ")


def to_markdown(rs: List[Dict[str, str]]) -> str:
    n = sum(int(r["signals"]) for r in rs if r["family"] != "human")
    lines = [
        "# Test table",
        "",
        "Generated by `python -m kat_speech.test_table` from the catalogue and `release_tolerances_v1.toml`.",
        "Do not edit by hand; tests fail if this file differs from the generator.",
        "",
        f"{len(rs)} groups; {n} synthetic signal records (each written as float and 16-bit files),",
        "plus the human tier. Roles: scored (pass/fail against the rule), ordering (pass if the order",
        "across levels holds), null (any numeric output for the invalid measure fails), report_only",
        "(measured, never judged), reference (human data compared against a published ceiling).",
        "",
        "| Family | Group | Role | Signals | Rates (Hz) | Pass rule | Basis | Source | Tool inputs |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rs:
        lines.append("| " + " | ".join(_cell(r[k]) for k in COLUMNS) + " |")
    return "\n".join(lines) + "\n"


def write(root: Path) -> None:
    rs = rows()
    (root / "docs" / "test_table.csv").write_text(to_csv(rs), encoding="utf-8", newline="\n")
    (root / "docs" / "TEST_TABLE.md").write_text(to_markdown(rs), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    write(target)
    print("wrote", target / "docs" / "TEST_TABLE.md")
