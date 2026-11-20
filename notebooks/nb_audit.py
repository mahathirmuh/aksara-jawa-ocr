"""Lembar audit manusia (fase 17; aturannya di CLAUDE.md, ditetapkan sebelum ada jawaban pemeriksa).

Dua hal yang belum pernah diperiksa manusia: label baris Kajawen (dari transkripsi Wikisource + penyelaras) dan pemilahan 92 halaman
NusaAksara menjadi cetak / tulisan tangan. `build` menulis satu berkas Excel yang tinggal diisi lewat daftar pilihan; `read` membaca
berkas yang sudah diisi dan menghitung ringkasannya.

  python notebooks/nb_audit.py build             # -> out/audit/audit_label_dan_halaman.xlsx (memuat citra NusaAksara: JANGAN di-commit)
  python notebooks/nb_audit.py read FILE [FILE2] # -> out/audit/summary.{json,md}; dua berkas = dua pemeriksa, kesepakatannya ikut dihitung
  python notebooks/nb_audit.py read FILE --skill="..." --name="..."   # isian pemeriksa (kemampuan baca, nama) dikoreksi; isi berkas tetap dicatat di samping koreksinya
  python notebooks/nb_audit.py export FILE       # putusan dan label pembetulan baris Kajawen -> kajawen-lines/data/audit_labels.tsv

Bantu baca Latin memakai alih aksara, tahap di luar OCR, jadi kodenya di `notebooks/` (aturan Scope). Lembar pemilahan halaman tidak
memuat pemilahan yang sekarang dipakai (pemeriksa menilai tanpa melihatnya).
"""

import csv
import io
import json
import random
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.insert(0, str(ROOT / "scripts"))

from rapidfuzz.distance import Levenshtein  # noqa: E402

OUT = ROOT / "out" / "audit"
BOOK = OUT / "audit_label_dan_halaman.xlsx"
REAL = ROOT / "data" / "real"
NOTO = ROOT / "fonts" / "NotoSansJavanese-Regular.ttf"
SEED = 0
SETS = {"segar": ("kajawen_fresh", 5), "dev": ("kajawen", 2)}  # nama set -> (folder, baris per halaman)
PRED = {"segar": ROOT / "out" / "kajawen_fresh" / "pred" / "fase9_ctrl.jsonl", "dev": ROOT / "out" / "kajawen" / "pred" / "fase9_ctrl.jsonl"}
LINES_PER_PAGE = 5
RESAMPLES = 10_000

SHEET_HELP, SHEET_LABELS, SHEET_PAGES, SHEET_SUMMARY, SHEET_MAP = "Petunjuk", "Label Kajawen", "Pemilahan halaman", "Ringkasan", "_peta"
OK_CHOICES = ("Ya", "Tidak", "Ragu")
PROBLEMS = ("Tepi baris: karakter kurang/lebih", "Aksara atau sandhangan salah", "Potongan bukan satu baris utuh", "Lainnya")
KIND_CHOICES = ("cetak", "tulisan tangan", "ragu")
SKILL = ("lancar", "bisa tetapi pelan", "tidak bisa (membandingkan bentuk)")  # tanpa koma: koma memisah butir daftar pilihan Excel
# kolom lembar label (1 = A)
# kolom jawaban tepat di kanan citra, supaya muat di layar laptop tanpa menggulir
L_NO, L_IMG, L_OK, L_PROBLEM, L_WRONG, L_FIXED, L_NOTE, L_TEXT, L_ID, L_SET = range(1, 11)
P_NO, P_ID, P_IMG, P_KIND, P_NOTE = range(1, 6)
IMG_W = 760


# ----------------------------------------------------------------------------------------------------------------------
# Sampel


def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def sample_lines(rows: list[dict], per_page: int, seed: int = SEED) -> list[dict]:
    """`per_page` baris acak tiap halaman (semua baris bila halamannya lebih pendek), urutan halaman dan baris tetap."""
    by_page: dict[str, list[dict]] = {}
    for r in rows:
        by_page.setdefault(r["source_id"], []).append(r)
    rng, out = random.Random(seed), []
    for page in sorted(by_page):
        lines = sorted(by_page[page], key=lambda r: r["image_path"])
        out += sorted(rng.sample(lines, min(per_page, len(lines))), key=lambda r: r["image_path"])
    return out


def label_sample() -> list[dict]:
    out = []
    for name, (folder, per_page) in SETS.items():
        for r in sample_lines(read_tsv(REAL / folder / "labels.tsv"), per_page):
            out.append({"set": name, "id": Path(r["image_path"]).name, "page": r["source_id"], "label": r["text"],
                        "path": REAL / folder / r["image_path"]})
    return out


def page_sample(rows: list[dict], per_page: int = LINES_PER_PAGE, seed: int = SEED) -> list[dict]:
    """Satu butir per halaman, urutan diacak, ID tanpa nomor halaman; baris contoh diundi per halaman."""
    by_page: dict[str, list[str]] = {}
    for r in rows:
        by_page.setdefault(r["source_id"], []).append(r["image_path"])
    order = sorted(by_page)
    random.Random(seed).shuffle(order)
    out = []
    for i, page in enumerate(order):
        lines = sorted(by_page[page])
        picked = sorted(random.Random(f"{seed}:{page}").sample(lines, min(per_page, len(lines))))
        out.append({"id": f"H{i + 1:03d}", "page": page, "images": picked})
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Citra untuk sel


def fit(img, width: int, height: int):
    from PIL import Image

    s = min(width / img.width, height / img.height)
    return img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)


def latin_font() -> str:
    """DejaVu Sans bawaan matplotlib: font bawaan PIL tidak punya ê dan é."""
    import matplotlib

    return str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf")


def label_picture(path: Path, label: str, latin: str = ""):
    """Potongan baris di atas, label yang sama dirender Noto di bawahnya dengan lebar yang sama, supaya bisa dibandingkan per aksara.

    `latin` (alih aksara label, bantu baca) ditulis kecil di baris ketiga.
    """
    from PIL import Image, ImageDraw, ImageFont

    from src.render import EmptyRender, RenderClipped, render_line

    crop = fit(Image.open(path).convert("L"), IMG_W, 60)
    try:
        ink = render_line(label, NOTO, size=48, pad=4)
        ink = fit(ink, crop.width, 64)
    except (EmptyRender, RenderClipped):
        ink = Image.new("L", (crop.width, 24), 255)
    left, gap = 44, 8
    canvas = Image.new("L", (left + IMG_W + gap, gap + crop.height + gap + ink.height + gap + (22 if latin else 0)), 255)
    canvas.paste(crop, (left, gap))
    canvas.paste(ink, (left, gap + crop.height + gap))
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default(size=12)
    draw.text((4, gap + crop.height // 2 - 7), "citra", fill=90, font=font)
    draw.text((4, gap + crop.height + gap + ink.height // 2 - 7), "label", fill=90, font=font)
    draw.line((left, gap + crop.height + gap // 2, left + IMG_W, gap + crop.height + gap // 2), fill=200)
    if latin:
        y = gap + crop.height + gap + ink.height + 4
        draw.text((4, y), "latin", fill=90, font=font)
        draw.text((left, y - 2), latin, fill=60, font=ImageFont.truetype(latin_font(), 15))
    return canvas


def page_picture(paths: list[Path]):
    from PIL import Image

    lines = [fit(Image.open(p).convert("L"), IMG_W, 50) for p in paths]
    gap = 8
    canvas = Image.new("L", (IMG_W + 2 * gap, gap + sum(i.height + gap for i in lines)), 255)
    y = gap
    for img in lines:
        canvas.paste(img, (gap, y))
        y += img.height + gap
    return canvas


def as_excel_image(picture):
    from openpyxl.drawing.image import Image as XlImage

    buf = io.BytesIO()
    picture.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    img = XlImage(buf)
    img.width, img.height = picture.width, picture.height
    return img


# ----------------------------------------------------------------------------------------------------------------------
# Menulis berkas


HELP = [
    ("Lembar audit: label baris Kajawen dan pemilahan halaman", "title"),
    ("Isi dua lembar berikutnya lewat daftar pilihan di tiap baris. Lembar Ringkasan menghitung sendiri. Tidak perlu mengetik aksara Jawa.", None),
    ("", None),
    ("Pemeriksa", "head"),
    ("", None),
    ("Lembar 'Label Kajawen'", "head"),
    ("Tiap baris memuat satu potongan baris majalah Kajawen (atas, 'citra') dan labelnya yang dirender dengan font Noto (bawah, 'label').", None),
    ("Pertanyaannya satu: apakah label memuat persis aksara yang tampak di citra, dari aksara pertama sampai terakhir?", None),
    ("Yang DIABAIKAN: beda bentuk huruf (font cetakan lama lawan Noto), spasi, dan noda atau potongan baris tetangga di tepi citra.", None),
    ("Yang DIPERIKSA: aksara, pasangan, sandhangan, dan tanda baca (pada). Perhatikan terutama dua-tiga aksara di AWAL dan AKHIR baris:", None),
    ("batas baris ditentukan program, jadi kesalahan paling mungkin adalah aksara yang kurang atau berlebih di tepi.", None),
    ("Kolom 'Sesuai?': Ya = label sama dengan citra. Tidak = ada yang berbeda. Ragu = citra tidak terbaca atau tidak yakin.", None),
    ("Bila Tidak: pilih 'Jenis masalah' dan isi 'Jumlah karakter salah' (perkiraan jumlah aksara/sandhangan yang salah, kurang, atau lebih).", None),
    ("'Label yang benar' boleh dikosongkan. Bila diisi (salin kolom 'Label (teks)' lalu betulkan), angka model bisa dihitung ulang.", None),
    ("Baris 'latin' di bawah label adalah alih aksara otomatis dari LABEL (bukan dari citra), hanya untuk membantu membaca.", None),
    ("", None),
    ("Lembar 'Pemilahan halaman'", "head"),
    ("Tiap baris memuat beberapa potongan baris dari SATU halaman sumber. Pilih jenis tulisannya:", None),
    ("cetak = huruf cetak (disusun dengan huruf timah atau font). tulisan tangan = reproduksi naskah tulisan tangan atau contoh aksara yang digambar tangan.", None),
    ("ragu = tidak bisa diputuskan dari potongan yang tampak. Urutan halaman diacak dan pemilahan yang sekarang dipakai sengaja tidak ditampilkan.", None),
    ("", None),
    ("Sesudah selesai: simpan berkas ini (tetap .xlsx) dan kirim balik. Jangan menghapus atau mengurutkan baris.", None),
    ("Citra halaman NusaAksara berlisensi non-komersial: berkas ini hanya untuk pemeriksaan, jangan disebarkan.", None),
]


def write_workbook(path: Path, labels: list[dict], pages: list[dict], latin=None) -> dict:
    """labels: {set, id, page, label, path}; pages: {id, page, paths}. Mengembalikan jumlah butir tiap lembar."""
    from openpyxl import Workbook
    from openpyxl.formatting.rule import CellIsRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter as col
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    bold, wrap = Font(bold=True), Alignment(wrap_text=True, vertical="center")
    head_fill = PatternFill("solid", start_color="D9D9D9")
    answer_fill = PatternFill("solid", start_color="FFF8DC")
    thin = Border(bottom=Side(style="thin", color="BFBFBF"))
    fills = {"good": PatternFill("solid", start_color="D8EFD3", end_color="D8EFD3"), "bad": PatternFill("solid", start_color="F6D0CC", end_color="F6D0CC"),
             "unsure": PatternFill("solid", start_color="FFE9A8", end_color="FFE9A8")}

    def header(ws, names, widths):
        for c, (name, width) in enumerate(zip(names, widths), 1):
            cell = ws.cell(1, c, name)
            cell.font, cell.fill, cell.alignment = bold, head_fill, Alignment(wrap_text=True, vertical="center", horizontal="center")
            ws.column_dimensions[col(c)].width = width
        ws.row_dimensions[1].height = 34
        ws.freeze_panes = "A2"

    def choice(ws, column, values, last_row, prompt):
        dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True, showErrorMessage=True,
                            errorTitle="Pilihan", error="Pilih salah satu dari daftar.", promptTitle="Pilih", prompt=prompt, showInputMessage=True)
        ws.add_data_validation(dv)
        dv.add(f"{col(column)}2:{col(column)}{last_row}")

    def colour(ws, column, last_row, good, bad, unsure):
        rng = f"{col(column)}2:{col(column)}{last_row}"
        for value, key in ((good, "good"), (bad, "bad"), (unsure, "unsure")):
            ws.conditional_formatting.add(rng, CellIsRule(operator="equal", formula=[f'"{value}"'], fill=fills[key]))

    # Petunjuk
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
            dv = DataValidation(type="list", formula1='"' + ",".join(SKILL) + '"', allow_blank=True)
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

    # Label Kajawen
    ws = wb.create_sheet(SHEET_LABELS)
    header(ws, ["No", "Citra (atas) dan label dirender (bawah)", "Sesuai?", "Jenis masalah (bila Tidak)", "Jumlah karakter salah",
                "Label yang benar (opsional)", "Catatan", "Label (teks)", "ID baris", "Set"],
           [5, 117, 10, 30, 11, 38, 26, 38, 27, 7])
    keep = []
    for i, item in enumerate(labels, 2):
        picture = label_picture(item["path"], item["label"], latin(item["label"]) if latin else "")
        img = as_excel_image(picture)
        keep.append(img)
        ws.add_image(img, f"{col(L_IMG)}{i}")
        ws.row_dimensions[i].height = picture.height * 0.75 + 6
        values = {L_NO: i - 1, L_ID: item["id"], L_TEXT: item["label"], L_SET: item["set"]}
        for c in range(1, L_SET + 1):
            cell = ws.cell(i, c, values.get(c))
            cell.alignment, cell.border = wrap, thin
            if c in (L_OK, L_PROBLEM, L_WRONG, L_FIXED, L_NOTE):
                cell.fill = answer_fill
        ws.cell(i, L_TEXT).font = ws.cell(i, L_FIXED).font = Font(name="Javanese Text", size=12)
    last = len(labels) + 1
    choice(ws, L_OK, OK_CHOICES, last, "Ya = label sama dengan citra")
    choice(ws, L_PROBLEM, PROBLEMS, last, "Isi bila Sesuai? = Tidak")
    count = DataValidation(type="whole", operator="between", formula1="0", formula2="200", allow_blank=True, showErrorMessage=True,
                           errorTitle="Angka", error="Isi bilangan bulat.")
    ws.add_data_validation(count)
    count.add(f"{col(L_WRONG)}2:{col(L_WRONG)}{last}")
    colour(ws, L_OK, last, "Ya", "Tidak", "Ragu")

    # Pemilahan halaman
    ws = wb.create_sheet(SHEET_PAGES)
    header(ws, ["No", "ID", "Potongan baris dari satu halaman", "Jenis tulisan", "Catatan"], [5, 8, 112, 16, 40])
    for i, item in enumerate(pages, 2):
        picture = page_picture(item["paths"])
        img = as_excel_image(picture)
        keep.append(img)
        ws.add_image(img, f"{col(P_IMG)}{i}")
        ws.row_dimensions[i].height = min(409, picture.height * 0.75 + 6)
        for c, value in ((P_NO, i - 1), (P_ID, item["id"]), (P_IMG, None), (P_KIND, None), (P_NOTE, None)):
            cell = ws.cell(i, c, value)
            cell.alignment, cell.border = wrap, thin
            if c in (P_KIND, P_NOTE):
                cell.fill = answer_fill
    last_page = len(pages) + 1
    choice(ws, P_KIND, KIND_CHOICES, last_page, "cetak / tulisan tangan / ragu")
    colour(ws, P_KIND, last_page, "cetak", "tulisan tangan", "ragu")

    # Ringkasan (rumus; Excel menghitungnya saat berkas dibuka)
    ws = wb.create_sheet(SHEET_SUMMARY)
    ws.column_dimensions["A"].width = 46
    for c in "BCD":
        ws.column_dimensions[c].width = 16
    ok, st = f"'{SHEET_LABELS}'!${col(L_OK)}$2:${col(L_OK)}${last}", f"'{SHEET_LABELS}'!${col(L_SET)}$2:${col(L_SET)}${last}"
    wrong, kind = f"'{SHEET_LABELS}'!${col(L_WRONG)}$2:${col(L_WRONG)}${last}", f"'{SHEET_PAGES}'!${col(P_KIND)}$2:${col(P_KIND)}${last_page}"
    rows = [("Label Kajawen", "set segar", "set dev", "semua"),
            ("Baris di sampel", f'=COUNTIF({st},"segar")', f'=COUNTIF({st},"dev")', "=B2+C2")]
    for name, value in (("Sesuai (Ya)", "Ya"), ("Tidak sesuai (Tidak)", "Tidak"), ("Ragu", "Ragu")):
        r = len(rows) + 1
        rows.append((name, f'=COUNTIFS({st},"segar",{ok},"{value}")', f'=COUNTIFS({st},"dev",{ok},"{value}")', f"=B{r}+C{r}"))
    rows += [("Belum diisi", "=B2-B3-B4-B5", "=C2-C3-C4-C5", "=D2-D3-D4-D5"),
             ("Baris bermasalah, % dari yang dinilai", '=IF(B3+B4+B5=0,"",B4/(B3+B4+B5))', '=IF(C3+C4+C5=0,"",C4/(C3+C4+C5))', '=IF(D3+D4+D5=0,"",D4/(D3+D4+D5))'),
             (f"Jumlah karakter salah (kolom {col(L_WRONG)})", f'=SUMIFS({wrong},{st},"segar")', f'=SUMIFS({wrong},{st},"dev")', "=B8+C8"),
             ("", "", "", ""),
             ("Pemilahan halaman", "jumlah", "", ""),
             ("Halaman", len(pages), "", ""),
             ("cetak", f'=COUNTIF({kind},"cetak")', "", ""),
             ("tulisan tangan", f'=COUNTIF({kind},"tulisan tangan")', "", ""),
             ("ragu", f'=COUNTIF({kind},"ragu")', "", ""),
             ("Belum diisi", "=B11-B12-B13-B14", "", "")]
    for r, values in enumerate(rows, 1):
        for c, value in enumerate(values, 1):
            cell = ws.cell(r, c, value)
            if r in (1, 10) or c == 1:
                cell.font = bold
    for c in "BCD":
        ws[f"{c}7"].number_format = "0.0%"

    # Peta ID halaman (lembar tersembunyi): nomor halaman sumber saja, bukan pemilahannya
    ws = wb.create_sheet(SHEET_MAP)
    ws.sheet_state = "hidden"
    ws.append(["id", "halaman"])
    for item in pages:
        ws.append([item["id"], item["page"]])
    for item in labels:
        ws.append([item["id"], item["page"]])

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return {"labels": len(labels), "pages": len(pages)}


def build() -> dict:
    import nb_helpers as nb

    labels = label_sample()
    nusa = REAL / "nusaaksara"
    pages = [{**p, "paths": [nusa / image for image in p["images"]]} for p in page_sample(read_tsv(nusa / "labels.tsv"))]
    out = write_workbook(BOOK, labels, pages, latin=nb.to_latin)
    out.update(file=str(BOOK.relative_to(ROOT)), megabytes=round(BOOK.stat().st_size / 1e6, 1), seed=SEED,
               lines_by_set=dict(Counter(item["set"] for item in labels)), pages_by_set={k: len({i["page"] for i in labels if i["set"] == k}) for k in SETS})
    (OUT / "build.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Membaca berkas yang sudah diisi


def clean(value) -> str:
    return unicodedata.normalize("NFC", str(value)).strip() if value is not None else ""


def read_workbook(path: Path) -> dict:
    from openpyxl import load_workbook

    wb = load_workbook(path)
    pages_of = {clean(a): clean(b) for a, b in wb[SHEET_MAP].iter_rows(min_row=2, max_col=2, values_only=True)}
    labels = []
    for row in wb[SHEET_LABELS].iter_rows(min_row=2, max_col=L_SET, values_only=True):
        if row[L_ID - 1] is None:
            continue
        wrong = row[L_WRONG - 1]
        labels.append({"set": clean(row[L_SET - 1]), "id": clean(row[L_ID - 1]), "page": pages_of[clean(row[L_ID - 1])], "label": clean(row[L_TEXT - 1]),
                       "ok": clean(row[L_OK - 1]).capitalize(), "problem": clean(row[L_PROBLEM - 1]),
                       "wrong": int(wrong) if isinstance(wrong, (int, float)) else None, "fixed": clean(row[L_FIXED - 1]).replace(" ", "")})
    kinds = {}
    for row in wb[SHEET_PAGES].iter_rows(min_row=2, max_col=P_NOTE, values_only=True):
        if row[P_ID - 1] is not None:
            kinds[pages_of[clean(row[P_ID - 1])]] = clean(row[P_KIND - 1]).lower()
    help_rows = {clean(a): clean(b) for a, b in wb[SHEET_HELP].iter_rows(max_col=2, values_only=True) if a}
    return {"labels": labels, "pages": kinds, "checker": {"name": help_rows.get("Nama pemeriksa", ""), "date": help_rows.get("Tanggal pemeriksaan", ""),
                                                           "skill": help_rows.get("Kemampuan membaca aksara Jawa", "")}}


def page_ci(rows: list[dict], top, bottom, resamples: int = RESAMPLES, seed: int = 0) -> list[float] | None:
    """SK 95% rasio sum(top) / sum(bottom) dengan halaman diresampel."""
    by_page: dict[str, list[float]] = {}
    for r in rows:
        acc = by_page.setdefault(r["page"], [0.0, 0.0])
        acc[0] += top(r)
        acc[1] += bottom(r)
    pages, rng, values = list(by_page.values()), random.Random(seed), []
    if not pages or sum(p[1] for p in pages) == 0:
        return None
    for _ in range(resamples):
        draw = [pages[rng.randrange(len(pages))] for _ in pages]
        den = sum(p[1] for p in draw)
        if den:
            values.append(sum(p[0] for p in draw) / den)
    values.sort()
    return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]]


def label_summary(rows: list[dict], hyps: dict[str, str] | None = None, resamples: int = RESAMPLES) -> dict:
    """Tingkat baris bermasalah (Tidak / yang dinilai), derau karakter, dan bila label pembetulan diisi: CER label dan CER model."""
    judged = [r for r in rows if r["ok"] in OK_CHOICES]
    no = [r for r in judged if r["ok"] == "Tidak"]
    out = {"lines": len(rows), "pages": len({r["page"] for r in rows}), "judged": len(judged), "blank": len(rows) - len(judged),
           **{k: sum(r["ok"] == v for r in judged) for k, v in (("yes", "Ya"), ("no", "Tidak"), ("unsure", "Ragu"))},
           "problems": dict(Counter(r["problem"] or "(tidak diisi)" for r in no))}
    if not judged:
        return out
    out["line_error_rate"] = len(no) / len(judged)
    out["line_error_rate_ci95_pages"] = page_ci(judged, lambda r: r["ok"] == "Tidak", lambda r: 1, resamples)
    out["line_error_rate_unsure_as_wrong"] = (len(no) + out["unsure"]) / len(judged)
    sure = [r for r in judged if r["ok"] != "Ragu"]
    counted = [r for r in sure if r["ok"] == "Ya" or r["wrong"] is not None]
    out["no_without_count"] = len(sure) - len(counted)
    if counted:
        chars = lambda r: len(r["label"])  # noqa: E731
        wrong = lambda r: 0 if r["ok"] == "Ya" else r["wrong"]  # noqa: E731
        out["char_noise"] = sum(map(wrong, counted)) / sum(map(chars, counted))
        out["char_noise_ci95_pages"] = page_ci(counted, wrong, chars, resamples)
        out["char_noise_lines"] = len(counted)
    # label pembetulan: baris Ya dianggap sudah benar, baris Tidak hanya ikut bila pembetulannya diisi
    fixed = [dict(r, truth=r["label"] if r["ok"] == "Ya" else r["fixed"]) for r in sure if r["ok"] == "Ya" or r["fixed"]]
    out["fixed_given"] = sum(r["ok"] == "Tidak" for r in fixed)
    if out["fixed_given"]:
        edits = lambda r: Levenshtein.distance(r["truth"], r["label"])  # noqa: E731
        out["label_cer"] = sum(map(edits, fixed)) / sum(len(r["truth"]) for r in fixed)
        out["label_cer_ci95_pages"] = page_ci(fixed, edits, lambda r: len(r["truth"]), resamples)
        out["label_cer_lines"] = len(fixed)
        if hyps is not None:
            read = [r for r in fixed if r["id"] in hyps]
            hyp = lambda r: hyps[r["id"]].replace(" ", "")  # noqa: E731
            for key, ref in (("model_cer_old_labels", "label"), ("model_cer_fixed_labels", "truth")):
                out[key] = sum(Levenshtein.distance(r[ref], hyp(r)) for r in read) / sum(len(r[ref]) for r in read)
            out["model_cer_lines"] = len(read)
    return out


def agreement(first: dict[str, str], second: dict[str, str]) -> dict:
    """Kesepakatan dua penilaian atas butir yang dinilai keduanya (dua kelas): persen dan kappa Cohen."""
    keys = sorted(set(first) & set(second))
    n = len(keys)
    if not n:
        return {"items": 0}
    same = sum(first[k] == second[k] for k in keys)
    classes = sorted({first[k] for k in keys} | {second[k] for k in keys})
    chance = sum((sum(first[k] == c for k in keys) / n) * (sum(second[k] == c for k in keys) / n) for c in classes)
    return {"items": n, "agree": same, "percent": 100 * same / n, "kappa": (same / n - chance) / (1 - chance) if chance < 1 else 1.0,
            "differ": [k for k in keys if first[k] != second[k]]}


def page_summary(kinds: dict[str, str], current: dict[str, str]) -> dict:
    """`kinds` = jawaban pemeriksa per halaman, `current` = pemilahan yang sekarang dipakai (cetak / tulisan tangan)."""
    decided = {p: k for p, k in kinds.items() if k in KIND_CHOICES[:2]}
    out = {"pages": len(kinds), "decided": len(decided), "unsure": sorted(p for p, k in kinds.items() if k == "ragu"),
           "blank": sum(k not in KIND_CHOICES for k in kinds.values()), "printed": sum(k == "cetak" for k in decided.values()),
           "handwritten": sum(k == "tulisan tangan" for k in decided.values())}
    out["against_current"] = agreement({p: current[p] for p in decided}, decided)
    return out


def hypotheses() -> dict[str, dict[str, str]]:
    out = {}
    for name, path in PRED.items():
        if path.exists():
            out[name] = {Path(r["image"]).name: r["hyp"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    return out


VERDICTS = {"Ya": "match", "Tidak": "differ", "Ragu": "undecided", "": "not judged"}
RELEASE = ROOT / "kajawen-lines" / "data" / "audit_labels.tsv"


def export(path: str, target: Path = RELEASE) -> dict:
    """Putusan pemeriksa per baris Kajawen untuk rilis data (Kajawen domain publik / CC BY-SA; tanpa catatan bebas pemeriksa)."""
    rows = read_workbook(Path(path))["labels"]
    folder = {"segar": "fresh/images", "dev": "images"}
    lines = ["image_path\tset\tverdict\tproblem\tcorrected_text"]
    for r in rows:
        problem = {PROBLEMS[0]: "line edge: characters missing or extra", PROBLEMS[1]: "wrong letter or sign",
                   PROBLEMS[2]: "crop is not one whole line", PROBLEMS[3]: "other", "": ""}[r["problem"]]
        lines.append("\t".join([f"{folder[r['set']]}/{r['id']}", "fresh" if r["set"] == "segar" else "development", VERDICTS[r["ok"]], problem, r["fixed"]]))
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"file": target.name, "lines": len(rows), "verdicts": dict(Counter(VERDICTS[r["ok"]] for r in rows))}


def read(paths: list[str], skill: str | None = None, name: str | None = None) -> dict:
    import nb_review as nr

    table = nr.page_table()
    current = {p: v["kind"] for p, v in table.items()}
    hyps = hypotheses()
    books = [read_workbook(Path(p)) for p in paths]
    if skill:  # koreksi atas isian pemeriksa: yang tertulis di berkas tetap disimpan
        books[0]["checker"].update(skill_in_file=books[0]["checker"]["skill"], skill=skill)
    if name:
        books[0]["checker"].update(name_in_file=books[0]["checker"]["name"], name=name)
    out = {"files": [Path(p).name for p in paths], "checkers": []}
    for book in books:
        entry = {"checker": book["checker"], "labels": {"all": label_summary(book["labels"], {k: v for h in hyps.values() for k, v in h.items()})}}
        for name in SETS:
            entry["labels"][name] = label_summary([r for r in book["labels"] if r["set"] == name], hyps.get(name))
        pages = page_summary(book["pages"], current)
        # CER cetak model resmi bila halaman yang diputuskan pemeriksa mengikuti pemeriksa (ragu dan kosong tetap pemilahan sekarang)
        human = {p: book["pages"][p] if book["pages"].get(p) in KIND_CHOICES[:2] else current[p] for p in current}
        printed = {p for p, k in human.items() if k == "cetak"}
        now = {p for p, k in current.items() if k == "cetak"}
        pages["printed_cer"] = {"current": {"script": nr.printed_cer(table, now, "e", "n"), "latin": nr.printed_cer(table, now, "le", "ln"),
                                            "pages": len(now), "lines": sum(table[p]["lines"] for p in now)}}
        if printed:
            pages["printed_cer"]["checker"] = {"script": nr.printed_cer(table, printed, "e", "n"), "latin": nr.printed_cer(table, printed, "le", "ln"),
                                               "pages": len(printed), "lines": sum(table[p]["lines"] for p in printed)}
        # sensitivitas untuk halaman ragu (ditambahkan sesudah jawaban dilihat): halaman ragu dikeluarkan dari, atau dimasukkan ke, baris cetak
        unsure = set(pages["unsure"])
        if unsure:
            cer = lambda group: {"script": nr.printed_cer(table, group, "e", "n"), "lines": sum(table[p]["lines"] for p in group)}  # noqa: E731
            pages["printed_cer"]["unsure_removed_from_print"] = cer(now - unsure)
            pages["printed_cer"]["unsure_added_to_print"] = cer(now | unsure)
        entry["pages"] = pages
        out["checkers"].append(entry)
    if len(books) == 2:
        a, b = books
        two = lambda book: {r["id"]: r["ok"] for r in book["labels"] if r["ok"] in OK_CHOICES[:2]}  # noqa: E731
        kind = lambda book: {p: k for p, k in book["pages"].items() if k in KIND_CHOICES[:2]}  # noqa: E731
        out["between_checkers"] = {"labels": agreement(two(a), two(b)), "pages": agreement(kind(a), kind(b))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "summary.md").write_text(markdown(out), encoding="utf-8")
    return out


def pct(x, digits: int = 2) -> str:
    return "-" if x is None else f"{100 * x:.{digits}f}%"


def ci(x) -> str:
    return "" if not x else f" [{100 * x[0]:.2f}; {100 * x[1]:.2f}]"


def markdown(out: dict) -> str:
    lines = ["# Audit label Kajawen dan pemilahan halaman (fase 17)", ""]
    for name, entry in zip(out["files"], out["checkers"]):
        c = entry["checker"]
        lines += [f"## {name}", "", f"Pemeriksa: {c['name'] or '(tidak diisi)'}" + (f" (di berkas tertulis: {c['name_in_file']})" if c.get("name_in_file") else "") + f"; tanggal: {c['date'] or '-'}; membaca aksara Jawa: {c['skill'] or '(tidak diisi)'}"
                  + (f" (di berkas tertulis: {c['skill_in_file']})" if c.get("skill_in_file") else ""), "",
                  "| Set | Baris | Dinilai | Ya | Tidak | Ragu | Baris bermasalah (SK halaman) | Bila Ragu dihitung salah | Derau karakter | CER label (pembetulan) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for key in ("segar", "dev", "all"):
            s = entry["labels"][key]
            lines.append(f"| {key} | {s['lines']} | {s['judged']} | {s['yes']} | {s['no']} | {s['unsure']} | "
                         f"{pct(s.get('line_error_rate'))}{ci(s.get('line_error_rate_ci95_pages'))} | {pct(s.get('line_error_rate_unsure_as_wrong'))} | {pct(s.get('char_noise'))}{ci(s.get('char_noise_ci95_pages'))} | "
                         f"{pct(s.get('label_cer'))}{ci(s.get('label_cer_ci95_pages'))} |")
        for key in ("segar", "dev"):
            s = entry["labels"][key]
            if "model_cer_old_labels" in s:
                lines += ["", f"Model resmi pada {s['model_cer_lines']} baris {key} yang labelnya dipastikan (Ya, atau Tidak dengan pembetulan): {pct(s['model_cer_old_labels'])} dengan label lama, "
                              f"{pct(s['model_cer_fixed_labels'])} dengan label yang dibetulkan (tanpa spasi)."]
        p = entry["pages"]
        a = p["against_current"]
        lines += ["", f"Pemilahan halaman: {p['decided']} dari {p['pages']} diputuskan ({p['printed']} cetak, {p['handwritten']} tulisan tangan), "
                      f"ragu {len(p['unsure'])}, kosong {p['blank']}."]
        if a["items"]:
            lines.append(f"Sama dengan pemilahan sekarang pada {a['agree']} dari {a['items']} halaman ({a['percent']:.1f}%), kappa {a['kappa']:.2f}; berbeda: "
                         f"{', '.join(a['differ']) or 'tidak ada'}.")
        cer = p["printed_cer"]
        if "checker" in cer:
            lines.append(f"CER cetak model resmi: {pct(cer['current']['script'])} ({cer['current']['lines']} baris, pemilahan sekarang) -> "
                         f"{pct(cer['checker']['script'])} ({cer['checker']['lines']} baris, pemilahan pemeriksa); Latin {pct(cer['current']['latin'])} -> {pct(cer['checker']['latin'])}.")
        if "unsure_removed_from_print" in cer:
            lines.append(f"Sensitivitas halaman ragu: tanpa halaman ragu yang sekarang cetak {pct(cer['unsure_removed_from_print']['script'])} "
                         f"({cer['unsure_removed_from_print']['lines']} baris); dengan halaman ragu yang sekarang tulisan tangan ikut cetak "
                         f"{pct(cer['unsure_added_to_print']['script'])} ({cer['unsure_added_to_print']['lines']} baris).")
        lines.append("")
    if "between_checkers" in out:
        for key, name in (("labels", "label (Ya/Tidak)"), ("pages", "halaman")):
            a = out["between_checkers"][key]
            if a["items"]:
                lines.append(f"Antar-pemeriksa, {name}: sama pada {a['agree']} dari {a['items']} ({a['percent']:.1f}%), kappa {a['kappa']:.2f}.")
    return "\n".join(lines) + "\n"


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        print(json.dumps(build(), indent=1))
    elif cmd == "read" and len([a for a in sys.argv[2:] if not a.startswith("--")]) in (1, 2):
        option = lambda key: next((a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith(f"--{key}=")), None)  # noqa: E731
        print(markdown(read([a for a in sys.argv[2:] if not a.startswith("--")], option("skill"), option("name"))))
    elif cmd == "export" and len(sys.argv) == 3:
        print(json.dumps(export(sys.argv[2]), indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
