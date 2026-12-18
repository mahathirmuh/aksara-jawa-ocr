"""Bagian 15 notebook: daftar centang karya terdahulu sama dengan Tabel I paper, dan notebook di git memuat sel itu."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))

import patch_nb_sota as ps  # noqa: E402


def text_of(outputs) -> str:
    return "".join(o["text"] if isinstance(o["text"], str) else "".join(o["text"]) for o in outputs if o["output_type"] == "stream")


def test_section_15_matches_table_one_of_the_paper():
    outputs = ps.run_cell()
    out = text_of(outputs)
    assert "12 dari 12 baris sama dengan Tabel I di docs/paper_v4/main.tex (12 baris di paper)" in out
    assert "karya yang memenuhi keempat ciri: Penelitian ini\n" in out
    assert sum(o["output_type"] == "display_data" for o in outputs) == 1
    table = next(o["data"]["text/html"] for o in outputs if o["output_type"] == "display_data")
    assert table.count("<tr>") == 13 and table.count("n.s.") == 5 and table.count("n/a") == 1


def test_a_changed_mark_or_number_is_caught():
    md, code = ps.cell_sources()
    for old, new in (('("Widiarti dkk. 2026", "halaman cetak", NO, YES, NO, YES, NO,', '("Widiarti dkk. 2026", "halaman cetak", NO, YES, YES, YES, NO,'),
                     ('"38,09%"', '"38,90%"'), ('NO, NS, NS, YES, NO, "doi:10.62527', 'NO, NS, NS, YES, "9%", "doi:10.62527')):
        assert code.count(old) == 1, old
        with pytest.raises(AssertionError, match="tidak sejalan"):
            ps.run_cell(code.replace(old, new))


def test_patch_replaces_the_old_cells_in_place():
    def cell(kind, src, ident, **more):
        return {"cell_type": kind, "id": ident, "metadata": {}, "source": ps.as_lines(src), **more}

    nb = {"cells": [cell("markdown", "# Judul", "a"), cell("markdown", "## 15. Tabel state of the art (paper: Tabel I)\n\nlama", "b"),
                    cell("code", "SOTA = [\n]\nprint(1)", "c", execution_count=30, outputs=[{"name": "stdout", "output_type": "stream", "text": ["1\n"]}]),
                    cell("markdown", "## 16. Faktor", "d")],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    info = ps.patch(nb, "2026-12-18", "mesin-uji")
    assert info["cells"] == 4 and [c["id"] for c in nb["cells"]] == ["a", "b", "c", "d"]
    md, code = ps.cell_sources()
    assert "".join(nb["cells"][1]["source"]) == md and "".join(nb["cells"][2]["source"]) == code
    new = nb["cells"][2]
    assert new["execution_count"] is None and new["outputs"][0]["text"][0].startswith("[catatan] ") and "2026-12-18 di mesin-uji" in new["outputs"][0]["text"][0]
    once = ps.dumps(nb)
    ps.patch(nb, "2026-12-18", "mesin-uji")
    assert ps.dumps(nb) == once


def test_committed_notebook_carries_the_current_section_15():
    if not ps.NOTEBOOK.exists():
        pytest.skip("notebook belum dibangun")
    nb = json.loads(ps.NOTEBOOK.read_text(encoding="utf-8"))
    md, code = ps.cell_sources()
    at = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith(ps.TITLE)]
    assert len(at) == 1 and "".join(nb["cells"][at[0]]["source"]) == md
    cell = nb["cells"][at[0] + 1]
    assert "".join(cell["source"]) == code and not any(o["output_type"] == "error" for o in cell["outputs"])
    assert "12 dari 12 baris sama dengan Tabel I" in text_of(cell["outputs"])
