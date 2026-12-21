"""Pasang bagian 15 (Tabel I sebagai daftar centang) ke notebook yang sudah dieksekusi, tanpa menjalankan ulang sel lain.

  python notebooks/patch_nb_sota.py                 # notebooks/aksara_ocr.ipynb
  python notebooks/patch_nb_sota.py BERKAS.ipynb

Bagian 15 hanya menampilkan daftar karya dan mencocokkannya dengan Tabel I di docs/paper_v4/main.tex: tanpa model, tanpa data
uji, dan tanpa butir di daftar bagian 21. Sumber kedua sel dibaca dari build_nb.py, sel kodenya dijalankan di sini (alat
penangkap keluaran dari patch_nb_fase19.py), lalu keduanya MENGGANTIKAN sel bagian 15 yang lama. Eksekusi utuh berikutnya
(build_nb.py + nbconvert) menggantikan hasil ini.
"""

import datetime
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import patch_nb_fase19 as p19  # noqa: E402

NOTEBOOK = p19.NOTEBOOK
TITLE = "## 15."
as_lines, dumps = p19.as_lines, p19.dumps


def cell_sources(text: str | None = None) -> tuple[str, str]:
    """Sumber sel teks dan sel kode bagian 15, persis seperti build_nb.py menuliskannya ke notebook."""
    text = p19.builder_text() if text is None else text
    m = re.search(r"M\(r'''\n(## 15\..*?)\n'''\)\n\nC\(r'''\n(.*?)\n'''\)\n", text, flags=re.S)
    assert m, "bagian 15 tidak ditemukan di build_nb.py"
    return m.group(1).strip("\n"), m.group(2).strip("\n")


def run_cell(code: str | None = None, text: str | None = None) -> list[dict]:
    outputs, checks = p19.run_cell(cell_sources(text)[1] if code is None else code, text)
    assert not checks, "bagian 15 tidak boleh menambah butir ke daftar bagian 21"
    return outputs


def note(today: str, machine: str) -> dict:
    return {"name": "stdout", "output_type": "stream", "text": (
        f"[catatan] Sel ini diganti sesudah eksekusi utuh terakhir dan dijalankan terpisah pada {today} di {machine} "
        "(tanpa kernel Jupyter; hanya membaca naskah paper). Keluaran sel lain berasal dari eksekusi utuh itu.\n")}


def patch(nb: dict, today: str, machine: str, text: str | None = None) -> dict:
    md, code = cell_sources(text)
    outputs = run_cell(code, text)
    assert outputs and not any(o["output_type"] == "error" for o in outputs)
    cells = nb["cells"]
    at = [i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith(TITLE)]
    assert len(at) == 1, at
    old = cells[at[0] + 1]
    assert old["cell_type"] == "code" and "SOTA = [" in "".join(old["source"]), "sel sesudah judul bagian 15 bukan sel tabel"
    cells[at[0]]["source"] = as_lines(md)
    old["source"] = as_lines(code)
    old["outputs"] = p19.stored([note(today, machine)] + outputs)
    old["execution_count"] = None
    return {"outputs": len(old["outputs"]), "cells": len(cells)}


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0]) if argv else NOTEBOOK
    raw = path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    assert dumps(nb) == raw, "berkas tidak dalam bentuk tulisan nbformat: jangan ditimpa"
    import platform
    info = patch(nb, datetime.date.today().isoformat(), platform.node())
    path.write_text(dumps(nb), encoding="utf-8")
    print(f"{path}: bagian 15 diganti ({info['outputs']} keluaran, {info['cells']} sel)")


if __name__ == "__main__":
    main()
