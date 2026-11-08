"""Bagi transkripsi halaman Kajawen (Wikisource) menjadi label per potongan baris.

Di luar repo (bagian dari tooling data uji, bukan engine OCR). Model penyelaras TIDAK ikut dievaluasi.

Cara kerja per halaman:
1. penyelaras membaca tiap potongan baris (greedy, praproses sama dengan `src.infer.predict`);
2. gabungan bacaan disejajarkan dengan transkripsi (Levenshtein global, tanpa spasi);
3. tiap batas antarbaris punya jendela calon di antara karakter terakhir baris atas dan karakter pertama baris bawah yang
   dibaca PERSIS sama dengan transkripsi; calon hanya di batas suku kata yang sah (bukan sebelum tanda/sandhangan);
4. batas dipilih bersama (Viterbi) dengan skor log P_CTC(label | citra) penyelaras untuk setiap baris;
5. aturan saring yang ditetapkan sebelum evaluasi (lihat RULES).

  python kajawen_align.py CKPT [--out DIR]     # -> DIR/images/*.png, DIR/labels.tsv, DIR/manifest.json, DIR/all_lines.jsonl
"""

import argparse
import csv
import os
import hashlib
import json
import re
import shutil
import sys
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from rapidfuzz.distance import Levenshtein

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("AKSARA_REPO", HERE.parent.parent)).resolve()  # akar repo aksara-jawa-ocr (folder ini ada di dalamnya)
sys.path.insert(0, str(REPO))

from src.dataset import to_tensor  # noqa: E402
from src.decode import greedy_decode  # noqa: E402
from src.infer import load_checkpoint, normalize_polarity  # noqa: E402
from src.tokenizer import nfc  # noqa: E402

import kajawen_text  # noqa: E402

MAX_WIN = 12             # karakter transkripsi yang boleh diperebutkan dua baris (lebih = batas tidak andal)
MIN_RUN = 3              # panjang minimum deret karakter yang dibaca persis sama untuk menjadi jangkar
REACH = 4                # calon batas boleh masuk sejauh ini ke dalam deret jangkar (jangkar palsu di tepi baris)
RULES = {
    "javanese_only": "label DAN jendela calon kedua batasnya hanya karakter blok aksara Jawa U+A980-U+A9DF (tanpa huruf "
                     "Latin, angka Arab, tanda baca Latin); jendela ditambahkan sesudah uji pengembangan: kata Latin di tepi "
                     "baris tidak bisa dinilai CTC dan terlempar ke baris tetangga",
    "no_javanese_digits": "label tanpa angka Jawa: cetakan Kajawen memakai angka Latin, transkripsi sering menggantinya "
                          "dengan angka Jawa berpada pangkat (ditambahkan sesudah uji pengembangan)",
    "min_len": 5,
    "max_height_pitch": 1.6,   # potongan lebih tinggi dari 1,6 x jarak baris = kemungkinan dua baris tergabung
    "max_aligner_cer": 0.5,    # jaring pengaman untuk baris yang salah tempat / bukan teks transkripsi
    "max_window": MAX_WIN,
    "min_anchor_run": MIN_RUN,
    "anchor_reach": REACH,
    "free_boundary": "baris di ujung rantai (batas hanya berjangkar satu sisi: awal halaman, sesudah baris sampah/hilang) dibuang",
}
JAVA_ONLY = re.compile(r"^[ꦀ-꧟]+$")
JAVA_DIGIT = re.compile("[\uA9D0-\uA9D9]")


def valid_break(t: str, b: int) -> bool:
    """Batas baris di posisi b sah bila karakter sesudahnya bukan tanda gabung (sandhangan, pangkon, cakra, ...)."""
    if b <= 0 or b >= len(t):
        return True
    return unicodedata.category(t[b]) not in ("Mn", "Mc")


@torch.no_grad()
def read_line(img: Image.Image, model, tok, device) -> tuple[str, torch.Tensor]:
    x = to_tensor(normalize_polarity(img)).unsqueeze(0).to(device)
    logits = model(x)
    hyp = greedy_decode(logits, torch.tensor([logits.shape[1]]), tok)[0]
    return hyp, logits[0].log_softmax(-1).float().cpu()


def ctc_score(logp: torch.Tensor, label: str, tok) -> float:
    """log P_CTC(label | citra); karakter di luar charset tidak bisa dinilai dan dilewati."""
    ids = [tok.char_to_id[c] for c in tok.to_visual(label) if c in tok.char_to_id]
    if not ids:
        return float(logp[:, 0].sum())              # label kosong = semua frame blank
    if len(ids) > logp.shape[0]:
        return -1e9
    loss = F.ctc_loss(logp[:, None, :], torch.tensor([ids]), torch.tensor([logp.shape[0]]), torch.tensor([len(ids)]),
                      blank=0, reduction="sum", zero_infinity=False)
    return -float(loss) if torch.isfinite(loss) else -1e9


def align_page(hyps: list[str], logps: list[torch.Tensor], text: str, tok) -> list[dict]:
    T = re.sub(r"\s+", "", text)
    hyps = [re.sub(r"\s+", "", h) for h in hyps]
    H = "".join(hyps)
    spans, pos = [], 0
    for h in hyps:
        spans.append((pos, pos + len(h)))
        pos += len(h)
    # Jangkar = deret >= MIN_RUN karakter yang sama persis dan bersambung di bacaan DAN transkripsi; satu karakter yang
    # kebetulan cocok di tepi baris bisa milik baris tetangga (terukur di uji sintetis), jadi tidak dipakai.
    blocks = [(i1, i2, j1) for tag, i1, i2, j1, _ in Levenshtein.opcodes(H, T) if tag == "equal"]
    first, last = [], []
    for a, b in spans:
        runs = [(max(a, i1) - i1 + j1, min(b, i2) - i1 + j1) for i1, i2, j1 in blocks if min(b, i2) - max(a, i1) >= MIN_RUN]
        first.append(runs[0][0] if runs else None)
        last.append(runs[-1][1] if runs else None)
    n = len(hyps)
    good = [first[i] is not None for i in range(n)]
    results = [{"hyp": hyps[i], "label": None, "status": "no_match" if not good[i] else None} for i in range(n)]

    # Rantai baris baik yang batas dalamnya andal; ujung rantai = batas satu sisi.
    chains, cur = [], []
    for i in range(n):
        if not good[i]:
            if cur:
                chains.append(cur)
            cur = []
            continue
        if cur and first[i] - last[cur[-1]] > MAX_WIN:
            chains.append(cur)
            cur = []
        if cur and first[i] < last[cur[-1]]:      # tumpang tindih (urutan baca tidak monoton): putus rantai
            chains.append(cur)
            cur = []
        cur.append(i)
    if cur:
        chains.append(cur)

    for chain in chains:
        bounds = []
        for k, i in enumerate(chain):
            if k == 0:
                lo, hi = max(0, first[i] - 2 * MAX_WIN), first[i] + REACH
            else:
                lo, hi = last[chain[k - 1]] - REACH, first[i] + REACH
            lo = max(lo, bounds[-1][0] + 1 if bounds else 0)
            cands = [b for b in range(lo, min(hi, len(T)) + 1) if valid_break(T, b)] or [first[i]]
            bounds.append(cands)
        end = chain[-1]
        lo = max(last[end] - REACH, bounds[-1][0] + 1)
        bounds.append([b for b in range(lo, min(len(T), last[end] + 2 * MAX_WIN) + 1) if valid_break(T, b)] or [last[end]])
        # Viterbi: skor baris i = log P_CTC(T[b_i:b_{i+1}] | citra i)
        best = {b: (0.0, [b]) for b in bounds[0]}
        for k, i in enumerate(chain):
            nxt = {}
            for b2 in bounds[k + 1]:
                options = [(s + ctc_score(logps[i], T[b1:b2], tok), path + [b2]) for b1, (s, path) in best.items() if b1 <= b2]
                if options:
                    nxt[b2] = max(options, key=lambda o: o[0])
            best = nxt
        score, path = max(best.values(), key=lambda o: o[0])
        for k, i in enumerate(chain):
            b1, b2 = path[k], path[k + 1]
            # teks di jendela calon batas: huruf Latin/angka tidak bisa dinilai CTC, jadi tidak jelas milik baris mana
            near = T[min(bounds[k]):max(bounds[k]) + 1] + T[min(bounds[k + 1]):max(bounds[k + 1]) + 1]
            results[i].update(label=T[b1:b2], start=b1, end=b2, win_before=len(bounds[k]) - 1, win_after=len(bounds[k + 1]) - 1,
                              free_start=k == 0, free_end=k == len(chain) - 1, window_text=near)
    return results


def sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--out", default=str(REPO / "data" / "real" / "kajawen"))
    ap.add_argument("--pages", nargs="*", help="hanya halaman ini (uji)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    torch.set_num_threads(4)
    model, tok = load_checkpoint(args.checkpoint, args.device)
    seg = json.loads((HERE / "lines.json").read_text(encoding="utf-8"))
    pages_meta = json.loads((HERE / "pages.json").read_text(encoding="utf-8"))
    wiki = json.loads((HERE / "wikitext.json").read_text(encoding="utf-8"))
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    rows, records, counts = [], [], {"lines": 0, "no_match": 0, "non_javanese": 0, "short": 0, "tall": 0, "aligner_cer": 0, "free_boundary": 0, "digits": 0,
                                     "kept": 0}
    for page in sorted(seg):
        if args.pages and page not in args.pages:
            continue
        meta = pages_meta[page]
        text = kajawen_text.clean(wiki[meta["title"]]["content"])
        lines = sorted(seg[page]["lines"], key=lambda l: (l["col"], l["idx"]))
        hyps, logps = [], []
        for ln in lines:
            h, lp = read_line(Image.open(HERE / "lines" / ln["image"]), model, tok, args.device)
            hyps.append(h)
            logps.append(lp)
        res = align_page(hyps, logps, text, tok)
        for ln, r in zip(lines, res):
            counts["lines"] += 1
            height = ln["box"][3] - ln["box"][1]
            label = r["label"]
            if label is None:
                status = "no_match"
            elif r["free_start"] or r["free_end"]:
                status = "free_boundary"
            elif not JAVA_ONLY.match(label or "x") or not JAVA_ONLY.match(r["window_text"] or "\uA980"):
                status = "non_javanese"
            elif JAVA_DIGIT.search(label):
                status = "digits"
            elif len(label) < RULES["min_len"]:
                status = "short"
            elif height > RULES["max_height_pitch"] * seg[page]["pitch"]:
                status = "tall"
            elif Levenshtein.distance(label, r["hyp"]) / max(1, len(label)) > RULES["max_aligner_cer"]:
                status = "aligner_cer"
            else:
                status = "kept"
            counts[status] += 1
            rec = {"page": page, "image": ln["image"], "box": ln["box"], "col": ln["col"], "idx": ln["idx"], "status": status,
                   **{k: v for k, v in r.items() if k not in ("status",)}}
            records.append(rec)
            if status in ("kept", "aligner_cer"):   # aligner_cer: hanya untuk analisis sensitivitas
                name = Path(ln["image"]).name
                shutil.copy(HERE / "lines" / ln["image"], out / "images" / name)
                rows.append({"image_path": f"images/{name}", "text": nfc(label), "source_id": f"kajawen_{page}",
                             "condition": "foto_majalah_cetak_1927_1928", "status": status})
        print(page, {k: sum(1 for r in records if r["page"] == page and r["status"] == k) for k in ("kept", "no_match",
              "free_boundary", "non_javanese", "digits", "short", "tall", "aligner_cer")}, flush=True)

    with (out / "labels.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "text", "source_id", "condition"], delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(r for r in rows if r["status"] == "kept")
    with (out / "labels_all.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "text", "source_id", "condition", "status"], delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    with (out / "all_lines.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    manifest = {"aligner": {"checkpoint": str(Path(args.checkpoint).resolve()), "sha1": sha1(Path(args.checkpoint))},
                "rules": RULES, "counts": counts, "pages": len({r["page"] for r in records}),
                "kept_pages": len({r["source_id"] for r in rows if r["status"] == "kept"}),
                "chars": sum(len(r["text"]) for r in rows if r["status"] == "kept"),
                "sources": {p: pages_meta[p] | {"revid": wiki[pages_meta[p]["title"]]["revid"],
                                                "quality": wiki[pages_meta[p]["title"]]["quality"]} for p in seg
                            if not args.pages or p in args.pages},
                "labels_sha1": sha1(out / "labels.tsv")}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(counts), f"{manifest['chars']} karakter, {manifest['kept_pages']} halaman")


if __name__ == "__main__":
    main()
