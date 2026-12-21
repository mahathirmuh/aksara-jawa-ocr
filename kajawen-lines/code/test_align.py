"""Uji penyelaras pada halaman sintetis: teks val dirender per potongan, bacaan dirusak di tepi, batas harus pulih."""
import random, sys, re
from pathlib import Path
HERE = Path(__file__).resolve().parent          # kajawen-lines/code
REPO = HERE.parent.parent                        # akar repo aksara-jawa-ocr
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import kajawen_align as ka
from src.render import render_line
from src.infer import load_checkpoint
rng = random.Random(0)
model, tok = load_checkpoint(REPO / "out/checkpoints/rep_base/best.pt", "cpu")
val = open(REPO / "data/splits/val.txt", encoding="utf-8").read().split("\n")[:60]
T = re.sub(r"\s+", "", "".join(val))
# potong teks di batas sah tiap 25-45 karakter
cuts, p = [0], 0
while p < len(T) - 50:
    p += rng.randint(25, 45)
    while not ka.valid_break(T, p): p += 1
    cuts.append(p)
cuts.append(len(T))
truth = [T[a:b] for a, b in zip(cuts, cuts[1:])][:30]
hyps, logps = [], []
for t in truth:
    img = render_line(t, str(REPO / "fonts/NotoSansJavanese-Regular.ttf"), 64)
    h, lp = ka.read_line(img, model, tok, "cpu")
    # rusak tepi bacaan: buang 0-2 karakter di awal/akhir, ganti satu karakter acak
    h = h[rng.randint(0, 2): len(h) - rng.randint(0, 2)]
    if len(h) > 4 and rng.random() < 0.5:
        i = rng.randrange(len(h)); h = h[:i] + "ꦏ" + h[i + 1:]
    hyps.append(h); logps.append(lp)
text = "".join(truth) + "ꦲꦏ꧀ꦱꦫ"  # teks ekor yang tidak ada di citra
res = ka.align_page(hyps, logps, "ꦗꦸꦢꦸꦭ꧀" + text, tok)  # teks kepala yang tidak ada di citra
ok = sum(r["label"] == t for r, t in zip(res, truth))
print(f"label tepat {ok}/{len(truth)}")
for r, t in zip(res, truth):
    if r["label"] != t: print("SALAH", repr(t), "->", repr(r["label"]), r.get("win_before"), r.get("win_after"))
for k, (r, t) in enumerate(zip(res, truth)):
    if r["label"] != t:
        i = k
        print("baris", i, "hyp", repr(hyps[i]), "next hyp", repr(hyps[i + 1]))
        a, b = truth[i], truth[i + 1]
        print(" benar :", ka.ctc_score(logps[i], a, tok), ka.ctc_score(logps[i + 1], b, tok))
        print(" pilihan:", ka.ctc_score(logps[i], res[i]["label"], tok), ka.ctc_score(logps[i + 1], res[i + 1]["label"], tok))
        print(" label i+1 dipilih", repr(res[i + 1]["label"]), "benar", repr(b))
        break
