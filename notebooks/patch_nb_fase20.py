"""Pasang bagian 19g (fase 20) ke notebook yang sudah dieksekusi, tanpa menjalankan ulang sel lain.

  python notebooks/patch_nb_fase20.py                 # notebooks/aksara_ocr.ipynb
  python notebooks/patch_nb_fase20.py BERKAS.ipynb

Bagian 19g hanya membaca `out/rep_seeds/summary_fase20.json` dan `docs/paper_v4/main.tex`, jadi tidak butuh torch, korpus,
atau GPU. Caranya sama dengan `patch_nb_fase19.py` (alat penangkap keluaran diambil dari sana): sumber kedua sel dibaca dari
build_nb.py, sel kodenya dijalankan di sini, lalu keduanya disisipkan sesudah bagian 19f. Keluaran sel lain tidak disentuh;
daftar bagian 21 tetap milik eksekusi utuh terakhir. Eksekusi utuh berikutnya (build_nb.py + nbconvert) menggantikan hasil ini.
"""

import datetime
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import patch_nb_fase19 as p19  # noqa: E402

NOTEBOOK = p19.NOTEBOOK
TITLE = "## 19g."
IDS = {"markdown": "fase20-19g-teks", "code": "fase20-19g-kode"}
START = "FASE20_PATH"          # awal sel kode 19g
AFTER = "FASE19_PATH"          # sel kode 19f: bagian baru disisipkan sesudahnya
as_lines, dumps = p19.as_lines, p19.dumps


def cell_sources(text: str | None = None) -> tuple[str, str]:
    """Sumber sel teks dan sel kode bagian 19g, persis seperti build_nb.py menuliskannya ke notebook."""
    text = p19.builder_text() if text is None else text
    m = re.search(r"M\(r'''\n(## 19g\..*?)\n'''\)\n\nC\(r'''\n(.*?)\n'''\)\n", text, flags=re.S)
    assert m, "bagian 19g tidak ditemukan di build_nb.py"
    return m.group(1).strip("\n"), m.group(2).strip("\n")


def toc_row(text: str | None = None, section: str = "19g") -> str:
    text = p19.builder_text() if text is None else text
    rows = [line + "\n" for line in text.splitlines() if line.startswith(f"| {section} |")]
    assert len(rows) == 1, rows
    return rows[0]


def run_cell(code: str | None = None, text: str | None = None) -> tuple[list[dict], list[tuple]]:
    """Sel kode 19g dengan nama-nama yang disediakan sel notebook sebelumnya. Mengembalikan (keluaran, CHECKS)."""
    return p19.run_cell(cell_sources(text)[1] if code is None else code, text)


def note(today: str, machine: str) -> dict:
    return {"name": "stdout", "output_type": "stream", "text": (
        f"[catatan] Sel ini ditambahkan sesudah eksekusi utuh terakhir dan dijalankan terpisah pada {today} di {machine} "
        "(tanpa kernel Jupyter; hanya membaca ringkasan fase 20 dan naskah paper). Keluaran sel lain, termasuk daftar bagian 21, "
        "berasal dari eksekusi utuh itu dan belum memuat butir bagian ini.\n")}


def patch(nb: dict, today: str, machine: str, text: str | None = None) -> dict:
    md, code = cell_sources(text)
    outputs, checks = run_cell(code, text)
    assert checks and not any(o["output_type"] == "error" for o in outputs)
    cells = [c for c in nb["cells"] if c.get("id") not in IDS.values()]          # menjalankan dua kali tidak menggandakan sel
    assert not any("".join(c["source"]).startswith(TITLE) for c in cells), "bagian 19g sudah ada dari eksekusi utuh: tidak perlu dipasang"
    at = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "".join(c["source"]).startswith(AFTER)]
    assert len(at) == 1, at
    new = [{"cell_type": "markdown", "id": IDS["markdown"], "metadata": {}, "source": as_lines(md)},
           {"cell_type": "code", "execution_count": None, "id": IDS["code"], "metadata": {},
            "outputs": p19.stored([note(today, machine)] + outputs), "source": as_lines(code)}]
    cells[at[0] + 1:at[0] + 1] = new
    head = "".join(cells[0]["source"])
    row, before = toc_row(text), toc_row(text, "19f")
    if row not in head:
        assert head.count(before) == 1
        head = head.replace(before, before + row)
    cells[0]["source"] = as_lines(head)
    nb["cells"] = cells
    return {"checks": len(checks), "outputs": len(new[1]["outputs"]), "cells": len(cells)}


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0]) if argv else NOTEBOOK
    raw = path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    assert dumps(nb) == raw, "berkas tidak dalam bentuk tulisan nbformat: jangan ditimpa"
    import platform
    info = patch(nb, datetime.date.today().isoformat(), platform.node())
    path.write_text(dumps(nb), encoding="utf-8")
    print(f"{path}: bagian 19g dipasang ({info['checks']} butir, {info['outputs']} keluaran, {info['cells']} sel)")


if __name__ == "__main__":
    main()
