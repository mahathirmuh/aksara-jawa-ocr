"""Fase 13 (post hoc): rincian galat model resmi per kelas karakter dan tumpang-tindih teks uji dengan teks latih.

1. Bacaan per baris model resmi di NusaAksara (deterministik; dibuat sekali, harus sama dengan laporan G3 20,3110%).
2. Suntingan per kelas karakter (penjajaran `compare_runs.alignment`) di 308 baris cetak NusaAksara dan di Kajawen.
3. Recall/presisi 44 aksara langka (codepoint blok Jawa di <= 150 baris train) di baris cetak.
4. Proporsi 12-gram (tanpa spasi) teks uji yang muncul di split train, dibanding 2.000 baris val (kontrol).

  python scripts/error_breakdown.py    # -> out/compare/error_breakdown.json (angka di paper bagian "Where the errors are")
"""

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "scripts"))

from compare_runs import alignment, score  # noqa: E402
from rep_seeds import cer, load_pred, load_reader  # noqa: E402
from src.tokenizer import nfc  # noqa: E402

OFFICIAL = "fase9_ctrl"
PRED = ROOT / "out" / "rep_seeds" / "pred" / f"{OFFICIAL}.jsonl"
OUT = ROOT / "out" / "compare" / "error_breakdown.json"
ABOVE = set("ꦀꦁꦂꦃ꦳ꦶꦷꦼ")
BELOW = set("ꦸꦹꦽꦾꦿ")
TALING = set("ꦺꦴꦵꦻ")
GRAM = 12


def official_predictions() -> None:
    """Bacaan model resmi di 745 baris NusaAksara, format sama dengan `rep_seeds.predict_run`."""
    if PRED.exists():
        return
    import torch
    from PIL import Image

    from eval_slant import kind

    torch.set_num_threads(4)
    read = load_reader(ROOT / "out" / "checkpoints" / OFFICIAL / "last_snapshot.pt")
    labels = ROOT / "data" / "real" / "nusaaksara" / "labels.tsv"
    rows = list(csv.DictReader(labels.open(encoding="utf-8", newline=""), delimiter="\t"))
    tmp = PRED.with_suffix(".part")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            hyp = read(Image.open(labels.parent / row["image_path"]))
            f.write(json.dumps({"image": row["image_path"], "page": row["source_id"], "kind": kind(row["source_id"]),
                                "ref": nfc(row["text"]), "hyp": hyp}, ensure_ascii=False) + "\n")
    tmp.rename(PRED)


def char_class(ch: str, rare: set[str]) -> str:
    if ch == " ":
        return "spasi"
    if ch in rare:
        return "langka"
    if ch in ABOVE:
        return "tanda atas"
    if ch in BELOW:
        return "tanda bawah/cakra"
    if ch in TALING:
        return "taling/tarung"
    if ch == "꧀":
        return "pangkon"
    if "꧐" <= ch <= "꧙":
        return "angka"
    if "꧁" <= ch <= "ꧏ" or ch in "꧞꧟":
        return "pada"
    if "ꦄ" <= ch <= "ꦲ":
        return "aksara"
    return "lain"


def breakdown(rows: list[dict], rare: set[str], no_space: bool = False) -> dict:
    edits, ref_n = Counter(), Counter()
    for r in rows:
        hyp = nfc(r["hyp"].replace(" ", "")) if no_space else r["hyp"]
        ref_n.update(char_class(c, rare) for c in r["ref"])
        for tag, i, j in alignment(r["ref"], hyp):
            if tag in ("replace", "delete"):
                edits[char_class(r["ref"][i], rare)] += 1
            elif tag == "insert":
                edits[char_class(hyp[j], rare)] += 1
    total = sum(edits.values())
    return {"edits": total, "chars": sum(ref_n.values()),
            "classes": {k: {"edits": v, "share": v / total, "ref_chars": ref_n[k],
                            "per_char": v / ref_n[k] if ref_n[k] else None} for k, v in edits.most_common()}}


def overlap(texts: dict[str, list[str]], train: list[str]) -> dict:
    grams = lambda s: {s[i:i + GRAM] for i in range(len(s) - GRAM + 1)}
    want = {name: [grams(t.replace(" ", "")) for t in lines] for name, lines in texts.items()}
    wanted = set().union(*(g for gs in want.values() for g in gs))
    found = set()
    for line in train:
        s = line.replace(" ", "")
        found.update(s[i:i + GRAM] for i in range(len(s) - GRAM + 1) if s[i:i + GRAM] in wanted)
    train_set = {line.replace(" ", "") for line in train}
    return {name: {"lines": len(gs), "gram_share": sum(len(g & found) for g in gs) / max(1, sum(len(g) for g in gs)),
                   "lines_fully_covered": sum(1 for g in gs if g and g <= found),
                   "lines_equal_to_train": sum(1 for t in texts[name] if t.replace(" ", "") in train_set)}
            for name, gs in want.items()}


def main() -> None:
    official_predictions()
    nusa = load_pred(OFFICIAL)
    printed = [r for r in nusa if r["kind"] == "cetak"]
    assert round(100 * cer(nusa), 4) == 20.311, "bacaan model resmi tidak sama dengan laporan G3"
    train = (ROOT / "data" / "splits" / "train.txt").read_text(encoding="utf-8").splitlines()
    containing = Counter(ch for line in train for ch in set(line))
    rare = {ch for ch, n in containing.items() if n <= 150 and "ꦀ" <= ch <= "꧟"}
    kajawen = [r for r in load_pred(OFFICIAL, ROOT / "out" / "kajawen" / "pred", no_space=True) if r["status"] == "kept"]
    hits, emitted, total = Counter(), Counter(), Counter()
    for r in printed:
        s = score(r["ref"], r["hyp"], frozenset(rare))
        hits.update(s["hits"])
        emitted.update(s["emitted"])
        total.update(c for c in r["ref"] if c in rare)
    val = (ROOT / "data" / "splits" / "val.txt").read_text(encoding="utf-8").splitlines()
    random.Random(0).shuffle(val)
    report = {
        "rare_codepoints": len(rare),
        "nusaaksara_printed": breakdown(printed, rare),
        "kajawen": breakdown(kajawen, rare, no_space=True),
        "rare_printed": {"n": sum(total.values()), "hits": sum(hits.values()), "emitted": sum(emitted.values()),
                         "emitted_codepoints": {f"U+{ord(c):04X}": n for c, n in emitted.items()}},
        "no_space_cer": {k: cer([r for r in load_pred(OFFICIAL, no_space=True) if f(r)]) for k, f in
                         (("semua", lambda r: True), ("cetak", lambda r: r["kind"] == "cetak"),
                          ("tulisan tangan", lambda r: r["kind"] != "cetak"))},
        "overlap_12gram": overlap({"nusaaksara_printed": [r["ref"] for r in printed], "nusaaksara_all": [r["ref"] for r in nusa],
                                   "kajawen": [r["ref"] for r in kajawen], "val_control": val[:2000]}, train),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
