"""Uji penyelaras: halaman sintetis, bacaan dirusak di tepi dan tengah, satu baris hilang dari segmentasi, satu baris sampah."""
import random, sys, re
from pathlib import Path
HERE = Path(__file__).resolve().parent          # kajawen-lines/code
REPO = HERE.parent.parent                        # akar repo aksara-jawa-ocr
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import kajawen_align as ka
from src.render import render_line
from src.infer import load_checkpoint
model, tok = load_checkpoint(REPO / "out/checkpoints/rep_base/best.pt", "cpu")
FONT = str(REPO / "fonts/NotoSansJavanese-Regular.ttf")
val = open(REPO / "data/splits/val.txt", encoding="utf-8").read().split("\n")
tot = ok = 0
SEEDS = [int(s) for s in sys.argv[1:]] or range(6)
for seed in SEEDS:
    rng = random.Random(seed)
    T = re.sub(r"\s+", "", "".join(val[seed * 80:(seed + 1) * 80]))
    cuts, p = [0], 0
    while p < len(T) - 50:
        p += rng.randint(25, 45)
        while not ka.valid_break(T, p): p += 1
        cuts.append(p)
    truth = [T[a:b] for a, b in zip(cuts, cuts[1:])][:25]
    missing = rng.randrange(3, 22)            # baris yang tidak terpotong segmentasi
    lines = [(i, t) for i, t in enumerate(truth) if i != missing]
    hyps, logps, ids = [], [], []
    for i, t in lines:
        h, lp = ka.read_line(render_line(t, FONT, 64), model, tok, "cpu")
        h = h[rng.randint(0, 4): len(h) - rng.randint(0, 4)]
        for _ in range(2):
            if len(h) > 6:
                j = rng.randrange(len(h)); h = h[:j] + rng.choice("ꦏꦤꦫꦭ") + h[j + 1:]
        hyps.append(h); logps.append(lp); ids.append(i)
    junk_at = rng.randrange(1, len(hyps) - 1)    # potongan bukan teks transkripsi (mis. nomor halaman, judul Latin)
    jh, jlp = ka.read_line(render_line("ꦥꦺꦴꦭꦶꦠꦶꦏ꧀ꦲꦩꦼꦫꦶꦏ", FONT, 64), model, tok, "cpu")
    hyps.insert(junk_at, jh); logps.insert(junk_at, jlp); ids.insert(junk_at, None)
    res = ka.align_page(hyps, logps, "".join(truth), tok)
    for i, r in zip(ids, res):
        if i is None:
            print(f"seed {seed}: baris sampah -> {r['status']} label {r['label']!r}")
            continue
        tot += 1; ok += r["label"] == truth[i]
        if r["label"] != truth[i]:
            print(f"seed {seed} baris {i} (hilang={missing}):", repr(truth[i][-6:]), repr(truth[i][:6]), "->", repr((r['label'] or '')[:6]), repr((r['label'] or '')[-6:]), r.get("win_before"), r.get("win_after"))
print(f"label tepat {ok}/{tot}")
# rincian: posisi batas benar vs jendela calon
import kajawen_align as ka2
from rapidfuzz.distance import Levenshtein
Tt = "".join(truth)
H = "".join(re.sub(r"\s+", "", h) for h in hyps)
true_start = {}
pos = 0
for k, t in enumerate(truth): true_start[k] = pos; pos += len(t)
for (i, r) in zip(ids, res):
    if i is not None and r["label"] != truth[i]:
        print("baris", i, "start benar", true_start[i], "dipilih", r.get("start"), "| end benar", true_start[i] + len(truth[i]), "dipilih", r.get("end"))
        print("  skor benar", ka2.ctc_score(logps[ids.index(i)], truth[i], tok), "dipilih", ka2.ctc_score(logps[ids.index(i)], r["label"], tok))
