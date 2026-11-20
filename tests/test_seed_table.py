"""Tabel CER per seed paper (scripts/seed_table.py): angka dari ringkasan yang ikut git, 10 lengan x 6 kolom."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import seed_table as st  # noqa: E402


def test_every_arm_has_three_seeds_on_both_sets_and_matches_the_reported_means():
    if not (st.RS / "summary_kraken.json").exists():
        pytest.skip("ringkasan replikasi tidak ada di mesin ini")
    data = st.values()
    assert set(data) == {arm for _, arm in st.ROWS} and len(st.ROWS) == 10
    assert all(len(printed) == len(kajawen) == 3 for printed, kajawen in data.values())
    mean = lambda xs: round(100 * sum(xs) / 3, 2)  # noqa: E731
    assert (mean(data["full"][0]), mean(data["full"][1])) == (15.97, 10.17)
    assert (mean(data["bare"][0]), mean(data["kraken"][0]), mean(data["krakenw4"][1])) == (89.51, 14.71, 11.31)


def test_paper_table_holds_the_generated_rows():
    rows = (ROOT / "docs" / "paper_v4" / "tab_seeds_each.tex").read_text(encoding="utf-8").strip()
    assert rows in (ROOT / "docs" / "paper_v4" / "main.tex").read_text(encoding="utf-8")
