"""Subset emas Kajawen (fase 18; aturannya di CLAUDE.md, ditetapkan sebelum ada label emas).

Menjawab temuan review "seleksi Kajawen bergantung pada model": sampel acak diambil dari SEMUA potongan halaman set segar, sebelum
saringan penyelaras, lalu seorang pembaca aksara menetapkan label tiap potongan dari citranya.

  python notebooks/nb_gold.py build        # -> out/audit/subset_emas_kajawen.xlsx (citra Kajawen saja, domain publik)
  python notebooks/nb_gold.py read FILE    # -> out/audit/gold_summary.{json,md}

Status saringan tiap potongan tidak ditampilkan ke pemeriksa. Draf label berasal dari transkripsi manusia Wikisource yang dipecah
penyelaras, bukan dari bacaan model yang dievaluasi. Bantu baca Latin memakai alih aksara, jadi kodenya ada di `notebooks/`.
"""

import json
import random
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.insert(0, str(ROOT / "kajawen-lines" / "code"))

from rapidfuzz.distance import Levenshtein  # noqa: E402

import nb_audit as na  # noqa: E402

OUT = ROOT / "out" / "audit"
BOOK = OUT / "subset_emas_kajawen.xlsx"
FRESH = ROOT / "data" / "real" / "kajawen_fresh"
CROPS = ROOT / "kajawen-lines" / "code" / "lines"
WEIGHTS = ROOT / "weights" / "aksara-jawa-ocr-fase9_ctrl.pt"
KNOWN = ROOT / "out" / "kajawen_fresh" / "pred" / "fase9_ctrl.jsonl"
READS = OUT / "gold_pred.json"
SEED, SIZE = 2, 132
SHEET_HELP, SHEET_LINES, SHEET_TEXT, SHEET_MAP = "Petunjuk", "Baris emas", "Transkripsi halaman", "_peta"
KINDS = ("Satu baris aksara utuh", "Baris terpotong atau tergabung", "Bukan teks aksara Jawa", "Tidak terbaca")
DRAFT_OK = ("Ya", "Tidak", "Tidak ada draf")
G_NO, G_IMG, G_KIND, G_OK, G_GOLD, G_NOTE, G_DRAFT, G_BEFORE, G_AFTER, G_PAGE, G_ID = range(1, 12)

HELP = [
    ("Subset emas Kajawen: label dari citra", "title"),
    ("Tiap baris lembar 'Baris emas' memuat satu potongan halaman majalah Kajawen. Potongannya diambil acak dari semua potongan halaman, "
     "jadi ada juga yang bukan baris teks (gambar, judul berhuruf Latin, garis) atau baris yang terpotong.", None),
    ("", None),
    ("Pemeriksa", "head"),
    ("", None),
    ("Yang diisi di tiap baris", "head"),
    ("1. 'Jenis potongan': pilih satu dari empat. Bila 'Bukan teks aksara Jawa' atau 'Tidak terbaca', kolom lain boleh dikosongkan.", None),
    ("2. 'Draf sesuai?': Ya bila draf label memuat persis aksara yang tampak di citra, dari aksara pertama sampai terakhir. Tidak bila ada "
     "yang berbeda. 'Tidak ada draf' bila baris 'label' di gambar kosong.", None),
    ("3. 'Label emas': isi HANYA bila draf tidak sesuai atau tidak ada. Tulis persis yang tampak di citra, tanpa spasi. Cara termudah: salin "
     "kolom 'Draf (teks)' lalu betulkan, atau salin potongan dari lembar 'Transkripsi halaman' (cari halamannya di kolom 'Halaman').", None),
    ("Yang diabaikan: beda bentuk huruf dengan font Noto, spasi, noda, dan potongan baris tetangga di tepi atas atau bawah.", None),
    ("Yang diperiksa: aksara, pasangan, sandhangan, tanda baca (pada), dan angka. Tulis yang TAMPAK, walau ejaannya terasa janggal.", None),
    ("Kolom 'Draf baris sebelum' dan 'Draf baris sesudah' membantu bila ada aksara yang tertukar tempat dengan baris tetangganya.", None),
    ("Baris 'latin' di gambar adalah alih aksara otomatis dari DRAF, hanya untuk membantu membaca.", None),
    ("", None),
    ("Sesudah selesai: simpan berkas ini (tetap .xlsx) dan kirim balik. Jangan menghapus atau mengurutkan baris.", None),
]


# ----------------------------------------------------------------------------------------------------------------------
# Sampel


def all_crops() -> list[dict]:
    return [json.loads(line) for line in (FRESH / "all_lines.jsonl").read_text(encoding="utf-8").splitlines()]


def sample(crops: list[dict], size: int = SIZE, seed: int = SEED) -> list[dict]:
    """Sampel acak sederhana dari semua potongan (sebelum saringan), diurutkan per halaman, kolom, dan baris supaya mudah dibaca."""
    ordered = sorted(crops, key=lambda c: c["image"])
    picked = random.Random(seed).sample(ordered, min(size, len(ordered)))
    return sorted(picked, key=lambda c: (c["page"], c["col"], c["idx"]))


def neighbours(crops: list[dict]) -> dict[str, tuple[str, str]]:
    """Draf label potongan sebelum dan sesudahnya di kolom yang sama (kosong bila tidak ada)."""
    by_column: dict[tuple, list[dict]] = {}
    for c in crops:
        by_column.setdefault((c["page"], c["col"]), []).append(c)
    out = {}
    for column in by_column.values():
        column.sort(key=lambda c: c["idx"])
        for i, c in enumerate(column):
            out[c["image"]] = (column[i - 1]["label"] or "" if i else "", column[i + 1]["label"] or "" if i + 1 < len(column) else "")
    return out


def page_texts(pages: set[str]) -> dict[str, str]:
    import kajawen_text

    here = ROOT / "kajawen-lines" / "code"
    meta = json.loads((here / "pages.json").read_text(encoding="utf-8"))
    wiki = json.loads((here / "wikitext.json").read_text(encoding="utf-8"))
    return {p: kajawen_text.clean(wiki[meta[p]["title"]]["content"]) for p in sorted(pages)}


# ----------------------------------------------------------------------------------------------------------------------
# Menulis berkas


def write_workbook(path: Path, items: list[dict], texts: dict[str, str], latin=None) -> dict:
    """items: {id, page, status, path, draft, before, after}. Status hanya ditulis ke lembar tersembunyi."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter as col
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    bold, wrap = Font(bold=True), Alignment(wrap_text=True, vertical="center")
    head_fill, answer_fill = PatternFill("solid", start_color="D9D9D9"), PatternFill("solid", start_color="FFF8DC")
    thin, jawa = Border(bottom=Side(style="thin", color="BFBFBF")), Font(name="Javanese Text", size=12)

    ws = wb.active
    ws.title = SHEET_HELP
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 34, 110
    row = 1
    for text, style in HELP:
        if style == "head" and text == "Pemeriksa":
            ws.cell(row, 1, text).font = bold
            for label in ("Nama pemeriksa", "Tanggal pemeriksaan", "Kemampuan membaca aksara Jawa"):
                row += 1
                ws.cell(row, 1, label)
                ws.cell(row, 2).fill = answer_fill
            dv = DataValidation(type="list", formula1='"' + ",".join(na.SKILL) + '"', allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"B{row}")
        else:
            cell = ws.cell(row, 1, text)
            ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=2)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if style:
                cell.font = Font(bold=True, size=14 if style == "title" else 11)
            elif len(text) > 130:
                ws.row_dimensions[row].height = 30
        row += 1

    ws = wb.create_sheet(SHEET_LINES)
    names = ["No", "Citra (atas) dan draf label dirender (bawah)", "Jenis potongan", "Draf sesuai?", "Label emas (bila draf tidak sesuai atau tidak ada)",
             "Catatan", "Draf (teks)", "Draf baris sebelum", "Draf baris sesudah", "Halaman", "ID"]
    for c, (name, width) in enumerate(zip(names, [5, 117, 27, 13, 42, 24, 40, 34, 34, 16, 27]), 1):
        cell = ws.cell(1, c, name)
        cell.font, cell.fill, cell.alignment = bold, head_fill, Alignment(wrap_text=True, vertical="center", horizontal="center")
        ws.column_dimensions[col(c)].width = width
    ws.row_dimensions[1].height = 34
    ws.freeze_panes = "A2"
    keep = []
    for i, item in enumerate(items, 2):
        picture = na.label_picture(item["path"], item["draft"], latin(item["draft"]) if latin and item["draft"] else "")
        img = na.as_excel_image(picture)
        keep.append(img)
        ws.add_image(img, f"{col(G_IMG)}{i}")
        ws.row_dimensions[i].height = picture.height * 0.75 + 6
        values = {G_NO: i - 1, G_DRAFT: item["draft"], G_BEFORE: item["before"], G_AFTER: item["after"], G_PAGE: item["page"], G_ID: item["id"],
                  G_KIND: item.get("kind"), G_OK: item.get("ok")}   # kind/ok: jawaban yang sudah ada (lembar susulan), kalau tidak kosong
        for c in range(1, G_ID + 1):
            cell = ws.cell(i, c, values.get(c))
            cell.alignment, cell.border = wrap, thin
            if c in (G_KIND, G_OK, G_GOLD, G_NOTE):
                cell.fill = answer_fill
            if c in (G_GOLD, G_DRAFT, G_BEFORE, G_AFTER):
                cell.font = jawa
    last = len(items) + 1
    for column, choices in ((G_KIND, KINDS), (G_OK, DRAFT_OK)):
        dv = DataValidation(type="list", formula1='"' + ",".join(choices) + '"', allow_blank=True, showErrorMessage=True,
                            errorTitle="Pilihan", error="Pilih salah satu dari daftar.")
        ws.add_data_validation(dv)
        dv.add(f"{col(column)}2:{col(column)}{last}")

    ws = wb.create_sheet(SHEET_TEXT)
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 18, 160
    ws.append(["Halaman", "Transkripsi halaman (Wikisource; untuk disalin)"])
    for c in (1, 2):
        ws.cell(1, c).font, ws.cell(1, c).fill = bold, head_fill
    for r, (page, text) in enumerate(texts.items(), 2):
        ws.cell(r, 1, page).alignment = Alignment(vertical="top")
        cell = ws.cell(r, 2, text)
        cell.alignment, cell.font = Alignment(wrap_text=True, vertical="top"), jawa
    ws.freeze_panes = "A2"

    ws = wb.create_sheet(SHEET_MAP)
    ws.sheet_state = "hidden"
    ws.append(["id", "halaman", "status"])
    for item in items:
        ws.append([item["id"], item["page"], item["status"]])

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return {"lines": len(items), "pages": len(texts)}


def build() -> dict:
    import nb_helpers as nb

    crops = all_crops()
    around = neighbours(crops)
    picked = sample(crops)
    items = [{"id": Path(c["image"]).name, "page": c["page"], "status": c["status"], "path": CROPS / c["image"], "draft": c["label"] or "",
              "before": around[c["image"]][0], "after": around[c["image"]][1]} for c in picked]
    out = write_workbook(BOOK, items, page_texts({c["page"] for c in picked}), latin=nb.to_latin)
    out.update(file=str(BOOK.relative_to(ROOT)), megabytes=round(BOOK.stat().st_size / 1e6, 1), seed=SEED, population=len(crops),
               population_by_status=dict(Counter(c["status"] for c in crops)), sample_by_status=dict(Counter(c["status"] for c in picked)),
               without_draft=sum(not i["draft"] for i in items))
    (OUT / "gold_build.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Membaca berkas yang sudah diisi


def plain(text: str) -> str:
    """NFC tanpa spasi dan tanpa pemisah lebar-nol: bentuk yang dibandingkan di set Kajawen."""
    return "".join(ch for ch in unicodedata.normalize("NFC", text) if not ch.isspace() and ch not in "​‌‍")


def entered(value) -> str:
    """Isi sel tanpa tulisan pengganti: sel yang seluruhnya berupa keterangan dalam kurung ("(kosong: draf sudah sesuai)",
    "(BELUM DIISI: perlu diisi manual)") dianggap kosong, karena itu keterangan pengisi dan bukan label atau pilihan."""
    text = na.clean(value)
    return "" if text.startswith("(") and text.endswith(")") else text


def read_workbook(path: Path) -> dict:
    from openpyxl import load_workbook

    wb = load_workbook(path)
    info = {na.clean(a): (na.clean(b), na.clean(c)) for a, b, c in wb[SHEET_MAP].iter_rows(min_row=2, max_col=3, values_only=True)}
    rows = []
    for row in wb[SHEET_LINES].iter_rows(min_row=2, max_col=G_ID, values_only=True):
        if row[G_ID - 1] is None:
            continue
        ident = na.clean(row[G_ID - 1])
        rows.append({"id": ident, "page": info[ident][0], "status": info[ident][1], "kind": na.clean(row[G_KIND - 1]),
                     "ok": entered(row[G_OK - 1]), "gold": plain(entered(row[G_GOLD - 1])), "draft": plain(entered(row[G_DRAFT - 1])),
                     "note": na.clean(row[G_NOTE - 1])})
    head = {na.clean(a): na.clean(b) for a, b in wb[SHEET_HELP].iter_rows(max_col=2, values_only=True) if a}
    return {"rows": rows, "checker": {"name": head.get("Nama pemeriksa", ""), "date": head.get("Tanggal pemeriksaan", ""),
                                      "skill": head.get("Kemampuan membaca aksara Jawa", "")}}


def final_label(row: dict) -> str | None:
    """Label emas sebuah potongan: ketikan pemeriksa bila ada, kalau tidak draf yang dinyatakan sesuai. None = bukan baris emas."""
    if row["kind"] not in KINDS[:2]:
        return None
    if row["gold"]:
        return row["gold"]
    return row["draft"] if row["ok"] == "Ya" and row["draft"] else None


def summary(rows: list[dict], hyps: dict[str, str], resamples: int = na.RESAMPLES) -> dict:
    """Ringkasan untuk satu kelompok potongan: jenis, baris emas, CER model resmi, dan mutu draf penyelaras."""
    gold = [dict(r, truth=final_label(r)) for r in rows if final_label(r) is not None]
    out = {"crops": len(rows), "pages": len({r["page"] for r in rows}), "kinds": dict(Counter(r["kind"] or "(belum diisi)" for r in rows)),
           "gold_lines": len(gold), "gold_chars": sum(len(g["truth"]) for g in gold),
           "text_lines_without_label": sum(r["kind"] in KINDS[:2] and final_label(r) is None for r in rows)}
    read = [g for g in gold if g["id"] in hyps]
    if read:
        edits = lambda g: Levenshtein.distance(g["truth"], plain(hyps[g["id"]]))  # noqa: E731
        out["model_cer"] = sum(map(edits, read)) / sum(len(g["truth"]) for g in read)
        out["model_cer_ci95_pages"] = na.page_ci(read, edits, lambda g: len(g["truth"]), resamples)
        out["model_cer_lines"] = len(read)
    drafted = [g for g in gold if g["draft"]]
    if drafted:
        out["draft_cer"] = sum(Levenshtein.distance(g["truth"], g["draft"]) for g in drafted) / sum(len(g["truth"]) for g in drafted)
        out["draft_exact"] = sum(g["truth"] == g["draft"] for g in drafted) / len(drafted)
        out["draft_lines"] = len(drafted)
    return out


def official_reads(rows: list[dict]) -> dict[str, str]:
    """Bacaan model resmi untuk potongan sampel: yang sudah ada dipakai, sisanya dibaca sekali dan disimpan."""
    hyps = {Path(r["image"]).name: r["hyp"] for r in map(json.loads, KNOWN.read_text(encoding="utf-8").splitlines())}
    if READS.exists():
        hyps.update(json.loads(READS.read_text(encoding="utf-8")))
    missing = [r for r in rows if r["id"] not in hyps]
    if missing:
        from PIL import Image

        from src.infer import load_checkpoint, predict

        model, tok = load_checkpoint(WEIGHTS, "cpu")
        new = {r["id"]: predict(Image.open(CROPS / r["page"] / r["id"]), model, tok) for r in missing}
        saved = json.loads(READS.read_text(encoding="utf-8")) if READS.exists() else {}
        READS.write_text(json.dumps(saved | new, ensure_ascii=False, indent=0), encoding="utf-8")
        hyps.update(new)
    return hyps


AUDIT = ROOT / "kajawen-lines" / "data" / "audit_labels.tsv"


def reader_overlap(rows: list[dict], audit: Path = AUDIT) -> dict:
    """Baris yang juga ada di sampel audit fase 17 (pembaca lain): apakah kedua pembaca memutuskan hal yang sama.

    Sama = keduanya menerima label, atau keduanya menolak dan menulis pembetulan yang sama. Post hoc: irisan dua sampel acak
    ini kecil dan tidak direncanakan, jadi hanya dilaporkan, bukan angka kesepakatan."""
    if not audit.exists():
        return {"lines": 0}
    first = {}
    for line in audit.read_text(encoding="utf-8").splitlines()[1:]:
        image, _, verdict, _, fixed = (line.split("\t") + [""] * 5)[:5]
        first[Path(image).name] = (verdict, plain(fixed))
    shared = [r for r in rows if r["id"] in first and r["kind"] in KINDS[:2] and final_label(r) is not None]
    second = lambda r: ("differ", r["gold"]) if r["gold"] else ("match", "")  # noqa: E731
    agree = sum(first[r["id"]][0] == second(r)[0] and (second(r)[0] == "match" or first[r["id"]][1] == second(r)[1]) for r in shared)
    return {"lines": len(shared), "agree": agree, "both_accept": sum(first[r["id"]][0] == "match" and not r["gold"] for r in shared)}


MISSING = OUT / "subset_emas_baris_belum_berlabel.xlsx"


def missing(path: str, target: Path = MISSING) -> dict:
    """Lembar susulan: hanya baris teks yang belum punya label akhir di berkas terisi, dengan jenis dan jawaban draf yang
    sudah diberikan terisi kembali. Pemeriksa tinggal menulis label emasnya (menyalin dari lembar transkripsi halaman)."""
    import nb_helpers as nb

    crops = all_crops()
    around = neighbours(crops)
    source = {Path(c["image"]).name: c for c in crops}
    todo = [r for r in read_workbook(Path(path))["rows"] if r["kind"] in KINDS[:2] and final_label(r) is None]
    items = []
    for r in todo:
        c = source[r["id"]]
        items.append({"id": r["id"], "page": c["page"], "status": c["status"], "path": CROPS / c["image"], "draft": c["label"] or "",
                      "before": around[c["image"]][0], "after": around[c["image"]][1], "kind": r["kind"], "ok": r["ok"] or None})
    out = write_workbook(target, items, page_texts({i["page"] for i in items}), latin=nb.to_latin)
    out.update(file=str(target.relative_to(ROOT)), lines=len(items))
    return out


def merged_rows(paths: list[str]) -> tuple[list[dict], dict]:
    """Baris berkas pertama, dengan jawaban berkas susulan menggantikan baris ber-ID sama yang di sana diberi label emas atau
    dinyatakan bukan baris teks. Baris susulan tanpa jawaban baru tidak mengubah apa pun."""
    book = read_workbook(Path(paths[0]))
    rows = {r["id"]: r for r in book["rows"]}
    for extra in paths[1:]:
        for r in read_workbook(Path(extra))["rows"]:
            if r["id"] in rows and (r["gold"] or r["kind"] in KINDS[2:]):
                rows[r["id"]] = dict(rows[r["id"]], kind=r["kind"], ok=r["ok"], gold=r["gold"], note=r["note"])
    return list(rows.values()), book["checker"]


def read(path: str, *extra: str) -> dict:
    rows, checker = merged_rows([path, *extra])
    book = {"checker": checker}
    hyps = official_reads(rows)
    kept = [r for r in rows if r["status"] == "kept"]
    rejected = [r for r in rows if r["status"] != "kept"]
    out = {"file": Path(path).name, "supplements": [Path(e).name for e in extra], "checker": book["checker"], "sample_by_status": dict(Counter(r["status"] for r in rows)),
           "all": summary(rows, hyps), "kept": summary(kept, hyps), "rejected": summary(rejected, hyps)}
    out["overlap_with_label_audit"] = reader_overlap(rows)
    if "model_cer" in out["kept"] and "model_cer" in out["rejected"]:
        out["rejected_minus_kept"] = out["rejected"]["model_cer"] - out["kept"]["model_cer"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gold_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "gold_summary.md").write_text(markdown(out), encoding="utf-8")
    return out


KIND_EN = dict(zip(KINDS, ("line", "cut or merged line", "not Javanese script", "illegible")))
EXPORT = ROOT / "kajawen-lines" / "data" / "fresh" / "gold_subset.tsv"


def export(path: str, target: Path = EXPORT, extra: tuple[str, ...] = ()) -> dict:
    """Putusan pemeriksa per potongan untuk dirilis: jenis potongan, status saringan, dan label emas (kosong bila tidak ada)."""
    rows = merged_rows([path, *extra])[0]
    lines = ["\t".join(["image_path", "filter_status", "crop_kind", "label_source", "gold_text"])]
    for r in rows:
        truth = final_label(r)
        source = "" if truth is None else "reader" if r["gold"] else "aligner label confirmed by the reader"
        lines.append("\t".join([f"fresh/images/{r['id']}", r["status"], KIND_EN.get(r["kind"], "not judged"), source, truth or ""]))
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"file": target.name, "crops": len(rows), "gold_lines": sum(final_label(r) is not None for r in rows)}


def markdown(out: dict) -> str:
    c = out["checker"]
    lines = ["# Subset emas Kajawen (fase 18)", "", f"Berkas: {out['file']}. Pemeriksa: {c['name'] or '(tidak diisi)'}; tanggal: {c['date'] or '-'}; "
             f"membaca aksara Jawa: {c['skill'] or '(tidak diisi)'}", "",
             "| Kelompok | Potongan | Baris emas | Karakter | CER model resmi, tanpa spasi (SK halaman) | CER draf penyelaras | Draf persis |", "|---|---|---|---|---|---|---|"]
    for key, name in (("all", "semua"), ("kept", "lolos saringan"), ("rejected", "ditolak saringan")):
        s = out[key]
        lines.append(f"| {name} | {s['crops']} | {s['gold_lines']} | {s['gold_chars']} | {na.pct(s.get('model_cer'))}{na.ci(s.get('model_cer_ci95_pages'))} | "
                     f"{na.pct(s.get('draft_cer'))} | {na.pct(s.get('draft_exact'), 1)} |")
    lines += ["", "Jenis potongan (semua): " + ", ".join(f"{k} {v}" for k, v in out["all"]["kinds"].items()) + "."]
    o = out.get("overlap_with_label_audit", {})
    if o.get("lines"):
        lines.append(f"Baris yang juga dinilai pembaca audit label: {o['lines']}; keputusan sama pada {o['agree']} (keduanya menerima label: {o['both_accept']}).")
    if "rejected_minus_kept" in out:
        lines.append(f"Ditolak - lolos: {100 * out['rejected_minus_kept']:+.2f} poin (deskriptif).")
    return "\n".join(lines) + "\n"


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        print(json.dumps(build(), indent=1))
    elif cmd == "read" and len(sys.argv) >= 3:
        print(markdown(read(*sys.argv[2:])))
    elif cmd == "export" and len(sys.argv) >= 3:
        print(json.dumps(export(sys.argv[2], extra=tuple(sys.argv[3:])), indent=1))
    elif cmd == "missing" and len(sys.argv) == 3:
        print(json.dumps(missing(sys.argv[2]), indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
