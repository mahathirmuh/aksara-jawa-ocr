"""Analisis tambahan untuk paper (model resmi fase9_ctrl, greedy, CPU, jalur praproses yang sama dengan src.evaluate):
1. SK 95% bootstrap per halaman untuk CER/NED absolut (cetak, tulisan tangan, semua).
2. Render ulang teks label 745 baris dengan font (javatext, Noto, Tuladha), dibaca model yang sama: memisahkan galat
   bentuk huruf dari galat bahasa. Hanya membaca label, tidak menyetel apa pun.
"""

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.append(str(REPO / "scripts"))

from PIL import Image  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

from eval_slant import kind  # noqa: E402
from src.infer import load_checkpoint, predict  # noqa: E402
from src.render import EmptyRender, RenderClipped, render_line  # noqa: E402
from src.tokenizer import nfc  # noqa: E402

LABELS = REPO / "data/real/nusaaksara/labels.tsv"
FONTS = {"javatext": REPO / "fonts/heldout/javatext.ttf", "Noto": REPO / "fonts/NotoSansJavanese-Regular.ttf",
         "Tuladha": REPO / "fonts/TuladhaJejegOT-Regular.ttf"}
model, tok = load_checkpoint(REPO / "out/checkpoints/fase9_ctrl/last_snapshot.pt", "cpu")
rows = list(csv.DictReader(LABELS.open(encoding="utf-8", newline=""), delimiter="\t"))


def make(ref, hyp, page):
    """(ref, hyp, halaman, suntingan, panjang ref, panjang terpanjang): jarak dihitung sekali per baris."""
    return (ref, hyp, page, Levenshtein.distance(ref, hyp), len(ref), max(len(ref), len(hyp)))


def stats(items):
    edits = sum(i[3] for i in items)
    return edits / sum(i[4] for i in items), edits / sum(i[5] for i in items)


def boot(items, n=10_000, seed=0):
    pages = defaultdict(list)
    for it in items:
        pages[it[2]].append(it)
    names = sorted(pages)
    rng = random.Random(seed)
    cers, neds = [], []
    for _ in range(n):
        sample = [it for p in rng.choices(names, k=len(names)) for it in pages[p]]
        c, d = stats(sample)
        cers.append(c)
        neds.append(d)
    cers.sort()
    neds.sort()
    q = lambda xs: (xs[int(0.025 * n)], xs[int(0.975 * n) - 1])
    return q(cers), q(neds)


real = defaultdict(list)
for r in rows:
    ref = nfc(r["text"])
    hyp = predict(Image.open(LABELS.parent / r["image_path"]), model, tok)
    item = make(ref, hyp, r["source_id"])
    real[kind(r["source_id"])].append(item)
    real["semua"].append(item)
out = {"real": {}}
for k, items in real.items():
    (c, d), (ci_c, ci_d) = stats(items), boot(items)
    out["real"][k] = {"lines": len(items), "pages": len({i[2] for i in items}), "cer": c, "cer_ci": ci_c, "ned": d, "ned_ci": ci_d}
    print(f"nyata {k:15} {len(items):3} baris: CER {c:.2%} [{ci_c[0]:.2%}, {ci_c[1]:.2%}]  NED {d:.2%} [{ci_d[0]:.2%}, {ci_d[1]:.2%}]")

out["rendered"] = {}
for fname, fpath in FONTS.items():
    groups = defaultdict(list)
    skipped = 0
    for r in rows:
        ref = nfc(r["text"])
        try:
            img = render_line(ref, fpath, 64)
        except (RenderClipped, EmptyRender):
            skipped += 1
            continue
        item = make(ref, predict(img, model, tok), r["source_id"])
        groups[kind(r["source_id"])].append(item)
        groups["semua"].append(item)
    out["rendered"][fname] = {"skipped": skipped}
    for k, items in groups.items():
        c, _ = stats(items)
        out["rendered"][fname][k] = {"lines": len(items), "cer": c}
    print(f"render {fname:8} (dilewati {skipped}): " + ", ".join(f"{k} {out['rendered'][fname][k]['cer']:.2%}" for k in ("cetak", "tulisan tangan", "semua")))
(Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "out" / "compare" / "paper_analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print("tersimpan", sys.argv[2] if len(sys.argv) > 2 else REPO / "out" / "compare" / "paper_analysis.json")
