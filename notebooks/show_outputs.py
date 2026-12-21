"""Ringkas keluaran notebook yang sudah dieksekusi: python show_outputs.py executed.ipynb [maks_baris_per_sel]"""

import re
import sys

import nbformat

ANSI = re.compile(r"\x1b\[[0-9;]*m")
nb = nbformat.read(sys.argv[1], as_version=4)
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 25
errors = 0
for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    first = next((l for l in cell.source.splitlines() if l.strip() and not l.startswith("#")), "")[:90]
    kinds, texts = [], []
    for out in cell.get("outputs", []):
        if out.output_type == "stream":
            texts += out.text.splitlines()
        elif out.output_type == "error":
            errors += 1
            kinds.append("ERROR")
            texts += [f"!! {out.ename}: {out.evalue}"] + [ANSI.sub("", t) for t in out.traceback[-6:]]
        else:
            data = out.get("data", {})
            kinds += [k for k in data if k != "text/plain"]
            if "text/plain" in data and not any(k.startswith("image/") or k == "text/html" for k in data):
                texts += data["text/plain"].splitlines()
    print(f"\n=== sel {i} [{', '.join(sorted(set(kinds))) or 'teks'}] {first}")
    shown = texts if len(texts) <= limit else texts[: limit // 2] + [f"... ({len(texts) - limit} baris) ..."] + texts[-limit // 2:]
    for line in shown:
        print("   ", line[:240])
print(f"\nsel dengan galat: {errors}")
