"""The committed test table is exactly what the generator produces, and covers every group."""

from pathlib import Path

from kat_speech import catalogue as c
from kat_speech import test_table as tt

DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_every_catalogue_group_has_one_row():
    groups = [r["group"] for r in tt.rows()]
    assert len(groups) == len(set(groups))
    assert {s.group for s in c.all_specs()} <= set(groups)


def test_judged_rows_have_a_rule_and_a_source():
    for r in tt.rows():
        if r["role"].split("/")[0] in ("scored", "ordering", "null"):
            assert r["pass_rule"] and r["source"], r["group"]


def test_committed_table_matches_generator():
    rs = tt.rows()
    assert (DOCS / "test_table.csv").read_text(encoding="utf-8") == tt.to_csv(rs)
    assert (DOCS / "TEST_TABLE.md").read_text(encoding="utf-8") == tt.to_markdown(rs)
