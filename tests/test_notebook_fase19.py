"""Bagian 19f notebook (fase 19): sel di build_nb.py berjalan dari berkas rilis saja dan semua butirnya cocok dengan paper."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))

import patch_nb_fase19 as pf  # noqa: E402

pytest.importorskip("openpyxl")   # sel memanggil nb_blind.sample()


def matches(checks) -> int:
    return sum(abs(round(value, digits) - paper) < max(tol, 0.5 * 10 ** (-digits)) + 1e-9 for _, paper, value, digits, tol in checks)


def text_of(outputs) -> str:
    return "".join(o["text"] if isinstance(o["text"], str) else "".join(o["text"]) for o in outputs if o["output_type"] == "stream")


def test_section_19f_runs_from_release_files_and_every_item_matches_the_paper():
    outputs, checks = pf.run_cell()
    assert len(checks) == 41 and matches(checks) == 41
    labels = [c[0] for c in checks]
    assert len(set(labels)) == len(labels) and all(label.startswith("fase 19 ") for label in labels)
    assert "41 dari 41 butir fase 19 cocok dengan paper" in text_of(outputs)
    assert sum(o["output_type"] == "display_data" for o in outputs) == 7
    assert not any(0xA980 <= ord(ch) <= 0xA9DF for o in outputs for ch in json.dumps(o, ensure_ascii=False))   # angka saja, tanpa teks label


def test_a_wrong_paper_number_is_counted_as_a_mismatch():
    md, code = pf.cell_sources()
    assert 'check("fase 19 emas: fine-tune - kontrol", -3.62,' in code
    outputs, checks = pf.run_cell(code.replace('check("fase 19 emas: fine-tune - kontrol", -3.62,', 'check("fase 19 emas: fine-tune - kontrol", -3.52,'))
    assert matches(checks) == 40 and "40 dari 41 butir fase 19 cocok" in text_of(outputs)


def test_patch_inserts_the_section_after_19e_once_and_leaves_other_cells_alone():
    def cell(kind, src, ident, **more):
        return {"cell_type": kind, "id": ident, "metadata": {}, "source": pf.as_lines(src), **more}

    nb = {"cells": [cell("markdown", "# Judul\n\n| Bagian | Isi | Waktu |\n|---|---|---|\n" + pf.TOC_19E + "| 20 | Gambar | menit |", "a"),
                    cell("code", "GOLD_PATH = 1\nprint(1)", "b", execution_count=41, outputs=[{"name": "stdout", "output_type": "stream", "text": ["1\n"]}]),
                    cell("markdown", "## 20. Gambar dan PDF paper", "c")],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    before = json.dumps(nb["cells"][1:], sort_keys=True)
    info = pf.patch(nb, "2026-12-06", "mesin-uji")
    assert info["checks"] == 41 and [c["id"] for c in nb["cells"]] == ["a", "b", pf.IDS["markdown"], pf.IDS["code"], "c"]
    assert json.dumps([nb["cells"][1], nb["cells"][4]], sort_keys=True) == before
    head = "".join(nb["cells"][0]["source"])
    assert head.count("| 19f |") == 1 and head.index("| 19e |") < head.index("| 19f |") < head.index("| 20 |")
    new = nb["cells"][3]
    assert new["execution_count"] is None and "".join(new["source"]) == pf.cell_sources()[1]
    assert new["outputs"][0]["text"][0].startswith("[catatan] ") and "2026-12-06 di mesin-uji" in new["outputs"][0]["text"][0]
    assert all(isinstance(o.get("text", []), list) for o in new["outputs"])
    once = pf.dumps(nb)
    pf.patch(nb, "2026-12-06", "mesin-uji")                       # dijalankan lagi: tidak menggandakan sel atau baris daftar isi
    assert pf.dumps(nb) == once and json.loads(once) == nb


def test_committed_notebook_carries_the_current_19f_cell_and_its_match_line():
    if not pf.NOTEBOOK.exists():
        pytest.skip("notebook belum dibangun")
    nb = json.loads(pf.NOTEBOOK.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).startswith("FASE19_PATH")]
    assert len(code) == 1 and "".join(code[0]["source"]) == pf.cell_sources()[1]
    assert not any(o["output_type"] == "error" for o in code[0]["outputs"])
    assert "41 dari 41 butir fase 19 cocok dengan paper" in text_of(code[0]["outputs"])
    assert pf.toc_row() in "".join(nb["cells"][0]["source"])
