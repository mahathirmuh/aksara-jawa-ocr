"""Jalankan ulang SATU sel yang gagal (demo beam, bagian 10) di CPU dan pasang keluarannya ke hasil eksekusi utuh.

Eksekusi utuh 2026-11-19 14:52 selesai dengan satu galat: GPU server mati (Xid 79) sebelum sel demo beam memuat model ke GPU.
Sel-sel sebelum latihan hafal dijalankan lagi di sini hanya untuk menyiapkan variabel, keluarannya dibuang.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""   # kernel anak mewarisinya: sel ini tidak menyentuh GPU
import nbformat
from nbclient import NotebookClient

full = nbformat.read("notebooks/checks/full_report.ipynb", 4)
bad = [i for i, c in enumerate(full.cells) if c.cell_type == "code" and any(o.output_type == "error" for o in c.outputs)]
assert len(bad) == 1, bad
target = full.cells[bad[0]]
assert "prefix_beam_search" in target.source and target.outputs[0].ename == "AcceleratorError"
overfit = next(i for i, c in enumerate(full.cells) if c.cell_type == "code" and "OVERFIT_TRIES" in c.source)
pick = next(i for i, c in enumerate(full.cells) if c.cell_type == "code" and "def pick_checkpoint" in c.source)
lm = next(i for i, c in enumerate(full.cells) if c.cell_type == "code" and c.source.startswith("LM_LINES"))
assert overfit < pick < lm < bad[0]
cells = [nbformat.v4.new_code_cell(c.source) for c in full.cells[:overfit] if c.cell_type == "code"]
cells.append(nbformat.v4.new_code_cell('from src.decode import cer\nfrom src.infer import load_checkpoint, predict\nOVERFIT_RUN = "nb_overfit32"\nassert DEVICE.type == "cpu", DEVICE'))
cells += [nbformat.v4.new_code_cell(full.cells[i].source) for i in (pick, lm, bad[0])]
mini = nbformat.v4.new_notebook(cells=cells)
NotebookClient(mini, timeout=1800, kernel_name="mahathir-aksara-ocr", resources={"metadata": {"path": "notebooks"}}).execute()
outs = mini.cells[-1].outputs
assert outs and all(o.output_type != "error" for o in outs), outs
note = nbformat.v4.new_output("stream", name="stdout", text=(
    "[catatan] Sel ini dijalankan ulang terpisah di CPU pada 2026-11-20. Pada eksekusi utuh 2026-11-19 GPU server mati "
    "(Xid 79) sebelum sel ini memuat model, jadi hanya sel ini yang gagal. Semua sel lain berasal dari eksekusi utuh itu.\n"))
target.outputs = [note] + list(outs)
nbformat.validate(full)
assert not any(o.output_type == "error" for c in full.cells if c.cell_type == "code" for o in c.outputs)
nbformat.write(full, "notebooks/checks/full_report_patched.ipynb")
print("ditulis; keluaran sel:", [o.output_type for o in target.outputs], "|", "".join(o.get("text", "") for o in outs if o.output_type == "stream").strip()[-160:])
