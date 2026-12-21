"""Bacaan mentah tiap model untuk dirilis, supaya selang kepercayaan dan nilai p di paper bisa dihitung ulang orang lain.

  python scripts/release_predictions.py          # tulis berkas rilis, lalu cocokkan dengan angka paper
  python scripts/release_predictions.py check    # hanya mencocokkan berkas yang sudah ada

Kajawen (citra domain publik): bacaan sebagai teks, satu berkas per model,
  kajawen-lines/predictions/dev/<model>.tsv      semua 2.670 potongan set pengembangan
  kajawen-lines/predictions/fresh/<model>.tsv    semua 2.639 potongan set uji segar (hanya model final)
NusaAksara (lisensi non-komersial, teks label tidak boleh disebarkan): HANYA angka per baris,
  docs/scores/nusaaksara_line_scores.tsv         model, citra, halaman, jenis, panjang label, panjang bacaan, suntingan
Bacaan model atas NusaAksara tidak ditulis: teksnya nyaris sama dengan label.
"""

import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RELEASE = ROOT / "kajawen-lines"
PRED = RELEASE / "predictions"
SCORES = ROOT / "docs" / "scores" / "nusaaksara_line_scores.tsv"
SETS = {  # nama -> (bacaan potongan berlabel, bacaan potongan sisanya, daftar semua potongan, label kept rilis)
    "dev": (ROOT / "out" / "kajawen" / "pred", ROOT / "out" / "kajawen" / "pred_extra", RELEASE / "data" / "lines.jsonl",
            RELEASE / "data" / "labels.tsv"),
    "fresh": (ROOT / "out" / "kajawen_fresh" / "pred", ROOT / "out" / "kajawen_fresh" / "pred_extra",
              RELEASE / "data" / "fresh" / "lines.jsonl", RELEASE / "data" / "fresh" / "labels.tsv"),
}
NUSA = ROOT / "out" / "rep_seeds" / "pred"
EXPECTED = {("dev", "fase9_ctrl"): 0.0850, ("fresh", "fase9_ctrl"): 0.0859}  # CER tanpa spasi model resmi di paper
SCORE_COLUMNS = ["model", "image", "page", "kind", "ref_len", "hyp_len", "edits", "ref_len_no_space", "edits_no_space"]


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def readings(folders: tuple[Path, Path], model: str) -> dict[str, str]:
    """Nama berkas potongan -> bacaan, dari bacaan potongan berlabel dan bacaan potongan sisanya."""
    out = {}
    for folder in folders:
        path = folder / f"{model}.jsonl"
        if path.exists():
            out.update({Path(r["image"]).name: r["hyp"] for r in jsonl(path)})
    return out


def crop_names(lines: Path) -> list[str]:
    rows = sorted(jsonl(lines), key=lambda r: (r["page"], r["col"], r["idx"]))
    return [Path(r["image"]).name for r in rows]


def write_set(name: str, target: Path = PRED) -> dict[str, int]:
    """Satu berkas per model: semua potongan yang dibacanya, urut halaman, kolom, baris.

    Model yang hanya membaca potongan berlabel (lengan fase 15) dirilis dengan potongan itu saja; jumlahnya dicetak.
    """
    labelled, extra, lines, _ = SETS[name]
    names = crop_names(lines)
    out = {}
    for path in sorted(labelled.glob("*.jsonl")):
        have = readings((labelled, extra), path.stem)
        read = [n for n in names if n in have]
        if len(read) < len(names):
            print(f"{name}/{path.stem}: hanya {len(read)} dari {len(names)} potongan yang dibaca model ini")
        (target / name).mkdir(parents=True, exist_ok=True)
        with (target / name / f"{path.stem}.tsv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE, quotechar=None)
            w.writerow(["image", "prediction"])
            for n in read:
                if "\t" in have[n] or "\n" in have[n] or "\r" in have[n]:
                    raise SystemExit(f"{name}/{path.stem}: bacaan {n} memuat tab atau baris baru")
                w.writerow([n, have[n]])
        out[path.stem] = len(read)
    return out


def complete_fresh(release: Path = RELEASE / "data" / "fresh", crops: Path = RELEASE / "code" / "lines") -> int:
    """Set segar dirilis dengan SEMUA potongannya, seperti set pengembangan: potongan tak berlabel disalin dari folder kerja
    tooling, dan `image` di lines.jsonl ditulis `images/<nama>` (bentuk yang sama dengan set pengembangan)."""
    rows = jsonl(release / "lines.jsonl")
    copied = 0
    for r in rows:
        name = Path(r["image"]).name
        if not (release / "images" / name).exists():
            shutil.copyfile(crops / r["page"] / name, release / "images" / name)
            copied += 1
        r["image"] = f"images/{name}"
    (release / "lines.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return copied


def score_rows(model: str, rows: list[dict]) -> list[list]:
    """Angka per baris dari bacaan NusaAksara. Teks label dan teks bacaan tidak ikut keluar."""
    from rapidfuzz.distance import Levenshtein

    out = []
    for r in rows:
        ref, hyp = r["ref"], r["hyp"]
        ref_ns, hyp_ns = ref.replace(" ", ""), hyp.replace(" ", "")
        out.append([model, Path(r["image"]).name, r["page"], r["kind"], len(ref), len(hyp), Levenshtein.distance(ref, hyp),
                    len(ref_ns), Levenshtein.distance(ref_ns, hyp_ns)])
    return out


def write_scores(target: Path = SCORES, folder: Path = NUSA) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(SCORE_COLUMNS)
        for path in sorted(folder.glob("*.jsonl")):
            for row in score_rows(path.stem, jsonl(path)):
                w.writerow(row)
                count += 1
    return count


def kajawen_cer(name: str, model: str, target: Path = PRED) -> float:
    """CER tanpa spasi pada baris kept, dihitung HANYA dari berkas rilis (label rilis + bacaan rilis)."""
    from rapidfuzz.distance import Levenshtein

    from src.tokenizer import nfc

    with (target / name / f"{model}.tsv").open(encoding="utf-8", newline="") as f:
        have = {r["image"]: r["prediction"] for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}
    with SETS[name][3].open(encoding="utf-8", newline="") as f:
        labels = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    edits = sum(Levenshtein.distance(nfc(r["text"]), have[Path(r["image_path"]).name].replace(" ", "")) for r in labels)
    return edits / sum(len(nfc(r["text"])) for r in labels)


def nusa_cer(model: str, kind: str | None = None, target: Path = SCORES) -> float:
    with target.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["model"] == model and kind in (None, r["kind"])]
    return sum(int(r["edits"]) for r in rows) / sum(int(r["ref_len"]) for r in rows)


def check() -> None:
    """Berkas rilis harus mereproduksi angka paper model resmi; kalau tidak, berhenti."""
    got = {f"Kajawen {name}": (kajawen_cer(name, model), want) for (name, model), want in EXPECTED.items()}
    got["NusaAksara cetak"] = (nusa_cer("fase9_ctrl", "cetak"), 0.1234)
    got["NusaAksara semua baris"] = (nusa_cer("fase9_ctrl"), 0.2031)
    for label, (value, want) in got.items():
        print(f"{label}: {100 * value:.2f}% (paper {100 * want:.2f}%)")
        if round(value, 4) != want:
            raise SystemExit(f"{label}: berkas rilis tidak mereproduksi angka paper")


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] != ["check"]:
        print(f"set segar: {complete_fresh()} potongan tak berlabel ditambahkan ke folder citra rilis")
        for name in SETS:
            done = write_set(name)
            print(f"{name}: {len(done)} model, {min(done.values(), default=0)} sampai {max(done.values(), default=0)} potongan per model")
        print(f"NusaAksara: {write_scores()} baris skor (tanpa teks)")
    check()


if __name__ == "__main__":
    main()
