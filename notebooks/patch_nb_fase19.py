"""Pasang bagian 19f (fase 19) ke notebook yang sudah dieksekusi, tanpa menjalankan ulang sel lain.

  python notebooks/patch_nb_fase19.py                 # notebooks/aksara_ocr.ipynb
  python notebooks/patch_nb_fase19.py BERKAS.ipynb

Bagian 19f hanya membaca berkas rilis (kajawen-lines/, out/rep_seeds/summary*.json), jadi bisa dijalankan di mesin tanpa torch,
tanpa korpus dan tanpa data NusaAksara. Eksekusi utuh notebook butuh semuanya itu. Skrip ini mengambil sumber kedua sel dari
build_nb.py, menjalankan sel kodenya di sini (tanpa kernel Jupyter: stdout dan tabel show_rows ditangkap seperti yang ditulis
kernel), lalu menyisipkannya sesudah bagian 19e. Keluaran sel lain tidak disentuh; daftar bagian 21 tetap milik eksekusi utuh
terakhir, dan sel 19f mencetak hitungan cocoknya sendiri. Eksekusi utuh berikutnya (build_nb.py + nbconvert) menggantikan hasil ini.
"""

import contextlib
import datetime
import html
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "notebooks" / "build_nb.py"
NOTEBOOK = ROOT / "notebooks" / "aksara_ocr.ipynb"
TITLE = "## 19f."
IDS = {"markdown": "fase19-19f-teks", "code": "fase19-19f-kode"}
TOC_19E = "| 19e | Subset emas Kajawen: 132 potongan acak sebelum saringan, dilabeli pembaca kedua (fase 18) | detik |\n"


def builder_text() -> str:
    return BUILDER.read_text(encoding="utf-8")


def cell_sources(text: str | None = None) -> tuple[str, str]:
    """Sumber sel teks dan sel kode bagian 19f, persis seperti build_nb.py menuliskannya ke notebook."""
    text = builder_text() if text is None else text
    m = re.search(r"M\(r'''\n(## 19f\..*?)\n'''\)\n\nC\(r'''\n(.*?)\n'''\)\n", text, flags=re.S)
    assert m, "bagian 19f tidak ditemukan di build_nb.py"
    return m.group(1).strip("\n"), m.group(2).strip("\n")


def toc_row(text: str | None = None) -> str:
    text = builder_text() if text is None else text
    rows = [line + "\n" for line in text.splitlines() if line.startswith("| 19f |")]
    assert len(rows) == 1, rows
    return rows[0]


def helpers(text: str | None = None) -> str:
    """Definisi show_rows dari build_nb.py (bukan salinan), supaya tabelnya sama dengan yang ditulis notebook."""
    text = builder_text() if text is None else text
    m = re.search(r"\nJV_STYLE = .*?(?=\n\ndef cp\()", text, flags=re.S)
    assert m and "def show_rows" in m.group(0), "show_rows tidak ditemukan di build_nb.py"
    return m.group(0)


class Capture(io.TextIOBase):
    """Urutan keluaran seperti kernel: teks stdout yang berurutan digabung, tiap tabel jadi satu display_data."""

    def __init__(self) -> None:
        self.outputs: list[dict] = []

    def write(self, s: str) -> int:
        if s:
            if self.outputs and self.outputs[-1]["output_type"] == "stream":
                self.outputs[-1]["text"] += s
            else:
                self.outputs.append({"name": "stdout", "output_type": "stream", "text": s})
        return len(s)

    def display(self, obj) -> None:
        self.outputs.append({"data": {"text/html": str(obj)}, "metadata": {}, "output_type": "display_data"})


def run_cell(code: str | None = None, text: str | None = None) -> tuple[list[dict], list[tuple]]:
    """Jalankan sel kode 19f dengan nama-nama yang disediakan sel notebook sebelumnya. Mengembalikan (keluaran, CHECKS)."""
    code = cell_sources(text)[1] if code is None else code
    cap = Capture()
    checks: list[tuple] = []
    for extra in (ROOT / "notebooks", ROOT / "scripts"):
        if str(extra) not in sys.path:
            sys.path.append(str(extra))
    space = {"__name__": "__notebook__", "json": json, "sys": sys, "np": np, "Path": Path, "html": html, "io": io, "Image": Image,
             "REPO": ROOT, "RS": ROOT / "out" / "rep_seeds", "CHECKS": checks,
             "load_json": lambda path: json.loads(Path(path).read_text(encoding="utf-8")),
             "check": lambda label, paper, computed, digits=2, tol=0.0: checks.append((label, paper, computed, digits, tol)),
             "display": cap.display, "HTML": lambda s: s}
    exec(helpers(text), space)
    with contextlib.redirect_stdout(cap):
        exec(compile(code, "<sel 19f>", "exec"), space)
    return cap.outputs, checks


def as_lines(s: str) -> list[str]:
    return s.splitlines(keepends=True)


def stored(outputs: list[dict]) -> list[dict]:
    """Bentuk tersimpan nbformat: teks multi-baris sebagai daftar baris."""
    out = []
    for o in outputs:
        o = json.loads(json.dumps(o))
        if o["output_type"] == "stream":
            o["text"] = as_lines(o["text"])
        else:
            o["data"] = {k: as_lines(v) for k, v in o["data"].items()}
        out.append(o)
    return out


def note(today: str, machine: str) -> dict:
    return {"name": "stdout", "output_type": "stream", "text": (
        f"[catatan] Sel ini ditambahkan sesudah eksekusi utuh terakhir dan dijalankan terpisah pada {today} di {machine} "
        "(tanpa GPU, tanpa kernel Jupyter; hanya membaca berkas rilis). Keluaran sel lain, termasuk daftar bagian 21, berasal dari "
        "eksekusi utuh itu dan belum memuat butir bagian ini.\n")}


def patch(nb: dict, today: str, machine: str, text: str | None = None) -> dict:
    md, code = cell_sources(text)
    outputs, checks = run_cell(code, text)
    assert checks and not any(o["output_type"] == "error" for o in outputs)
    cells = [c for c in nb["cells"] if c.get("id") not in IDS.values()]          # menjalankan dua kali tidak menggandakan sel
    assert not any("".join(c["source"]).startswith(TITLE) for c in cells), "bagian 19f sudah ada dari eksekusi utuh: tidak perlu dipasang"
    at = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "".join(c["source"]).startswith("GOLD_PATH")]
    assert len(at) == 1, at
    new = [{"cell_type": "markdown", "id": IDS["markdown"], "metadata": {}, "source": as_lines(md)},
           {"cell_type": "code", "execution_count": None, "id": IDS["code"], "metadata": {},
            "outputs": stored([note(today, machine)] + outputs), "source": as_lines(code)}]
    cells[at[0] + 1:at[0] + 1] = new
    head = "".join(cells[0]["source"])
    row = toc_row(text)
    if row not in head:
        assert head.count(TOC_19E) == 1
        head = head.replace(TOC_19E, TOC_19E + row)
    cells[0]["source"] = as_lines(head)
    nb["cells"] = cells
    return {"checks": len(checks), "outputs": len(new[1]["outputs"]), "cells": len(cells)}


def dumps(nb: dict) -> str:
    return json.dumps(nb, indent=1, ensure_ascii=False, sort_keys=True) + "\n"   # sama dengan tulisan nbformat


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0]) if argv else NOTEBOOK
    raw = path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    assert dumps(nb) == raw, "berkas tidak dalam bentuk tulisan nbformat: jangan ditimpa"
    import platform
    info = patch(nb, datetime.date.today().isoformat(), platform.node())
    path.write_text(dumps(nb), encoding="utf-8")
    print(f"{path}: bagian 19f dipasang ({info['checks']} butir, {info['outputs']} keluaran, {info['cells']} sel)")


if __name__ == "__main__":
    main()
