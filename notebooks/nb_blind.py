"""Fase 19: transkripsi buta ganda + adjudikasi untuk set segar Kajawen (P0 review round 2; aturan di CLAUDE.md).

Dua pembaca aksara menyalin potongan yang sama dari citranya saja: tanpa draf, tanpa label penyelaras, tanpa transkripsi
halaman. Perbedaan mereka diputuskan di lembar adjudikasi. Bacaan model diambil dari berkas rilis (tidak ada model yang
dijalankan), jadi skrip ini hanya butuh rapidfuzz, openpyxl, dan Pillow.

  python notebooks/nb_blind.py build                         # -> out/audit/transkripsi_buta_pembaca_{A,B}.xlsx
  python notebooks/nb_blind.py compare BERKAS_A BERKAS_B     # kesepakatan sebelum adjudikasi + out/audit/transkripsi_buta_adjudikasi.xlsx
  python notebooks/nb_blind.py read BERKAS_A BERKAS_B ADJ    # label akhir, CER resmi / fine-tune / kontrol -> out/audit/blind_summary.*
  python notebooks/nb_blind.py export BERKAS_A BERKAS_B ADJ  # -> kajawen-lines/data/fresh/blind_subset.tsv
  python notebooks/nb_blind.py draft                         # analisis SEMENTARA dengan draf penyelaras sebagai label pengganti
                                                             #    -> out/rep_seeds/summary_fase19_draft.* (BUKAN hasil transkripsi)

Berkas Excel hanya memuat citra Kajawen (domain publik), tetapi tetap di out/audit (diabaikan git) sampai terisi.
"""

import csv
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.append(str(ROOT / "scripts"))

from rapidfuzz.distance import Levenshtein  # noqa: E402

import fase19 as f19  # noqa: E402
import nb_audit as na  # noqa: E402
from nb_gold import KINDS  # noqa: E402

OUT = ROOT / "out" / "audit"
FRESH = ROOT / "kajawen-lines" / "data" / "fresh"
SEED = 3
SIZES = {"kept": 30, "rejected": 60}
READERS = ("A", "B")
BOOKS = {r: OUT / f"transkripsi_buta_pembaca_{r}.xlsx" for r in READERS}
ADJ = OUT / "transkripsi_buta_adjudikasi.xlsx"
EXPORT = FRESH / "blind_subset.tsv"
DRAFT = ROOT / "out" / "rep_seeds" / "summary_fase19_draft.json"
SHEET_HELP, SHEET_LINES, SHEET_MAP = "Petunjuk", "Transkripsi", "_peta"
B_NO, B_IMG, B_KIND, B_REASON, B_TEXT, B_NOTE, B_ID = range(1, 8)
A_NO, A_IMG, A_KIND_A, A_KIND_B, A_TEXT_A, A_TEXT_B, A_VERDICT, A_FINAL, A_REASON, A_ID = range(1, 11)
TEXT_KINDS = KINDS[:2]
VERDICTS = ("A", "B", "Label lain", "Bukan teks aksara Jawa", "Tidak terbaca")
RESAMPLES = 10_000

HELP = [
    ("Transkripsi buta potongan majalah Kajawen", "title"),
    ("Tiap baris lembar 'Transkripsi' memuat satu potongan halaman majalah Kajawen (1927-1928). Potongannya diambil acak dari semua "
     "potongan halaman, jadi ada juga yang bukan baris teks (gambar, judul berhuruf Latin, garis) atau baris yang terpotong.", None),
    ("Tidak ada draf dan tidak ada contoh jawaban: salin HANYA dari yang tampak di citra. Mohon tidak membuka transkripsi Wikisource, "
     "tidak memakai alat OCR atau asisten AI, dan tidak berunding dengan pembaca lain sampai kedua berkas dikumpulkan.", None),
    ("", None),
    ("Pemeriksa", "head"),
    ("", None),
    ("Yang diisi di tiap baris", "head"),
    ("1. 'Jenis potongan': pilih satu dari empat.", None),
    ("2. 'Alasan': wajib diisi bila jenisnya 'Bukan teks aksara Jawa', 'Tidak terbaca', atau 'Baris terpotong atau tergabung' "
     "(mis. huruf Latin, gambar, tinta pudar, dua baris menyatu).", None),
    ("3. 'Transkripsi aksara': untuk baris aksara, ketik persis yang tampak, dari aksara pertama sampai terakhir, tanpa spasi, dengan papan "
     "ketik aksara Jawa Unicode. Tulis yang TAMPAK, walau ejaannya terasa janggal. Bagian yang tidak terbaca ditandai dengan tanda tanya (?).", None),
    ("Yang disalin: aksara, pasangan, sandhangan, tanda baca (pada), dan angka. Yang diabaikan: noda dan potongan baris tetangga di tepi "
     "atas atau bawah citra.", None),
    ("Sesudah selesai: simpan berkas ini (tetap .xlsx) dan kirim balik. Jangan menghapus atau mengurutkan baris.", None),
]


# ----------------------------------------------------------------------------------------------------------------------
# Sampel


def crops() -> list[dict]:
    return [json.loads(line) for line in (FRESH / "lines.jsonl").read_text(encoding="utf-8").splitlines()]


def seen_before() -> set[str]:
    """Potongan yang label atau drafnya pernah dilihat seorang pembaca: subset emas dan sampel audit label set segar."""
    gold = {f19.name_of(r["image_path"]) for r in f19.read_tsv(FRESH / "gold_subset.tsv")}
    audit = {f19.name_of(r["image_path"]) for r in f19.read_tsv(FRESH.parent / "audit_labels.tsv") if r["set"] == "fresh"}
    return gold | audit


def stratum(crop: dict) -> str:
    return "kept" if crop["status"] == "kept" else "rejected"


def sample(pool: list[dict] | None = None, skip: set[str] | None = None, sizes: dict | None = None, seed: int = SEED) -> list[dict]:
    """Sampel berlapis (lolos saringan / ditolak) dari potongan yang belum pernah dilihat pembaca. ID diberi sesudah urutan
    diacak, jadi nomor ID tidak membawa lapisnya."""
    pool = crops() if pool is None else pool
    skip = seen_before() if skip is None else skip
    sizes = SIZES if sizes is None else sizes
    rng = random.Random(seed)
    picked = []
    for name in sorted(sizes):
        layer = sorted((c for c in pool if stratum(c) == name and f19.name_of(c["image"]) not in skip), key=lambda c: c["image"])
        picked += rng.sample(layer, min(sizes[name], len(layer)))
    rng.shuffle(picked)
    return [{"id": f"T{i:03d}", "image": f19.name_of(c["image"]), "page": c["page"], "status": c["status"], "stratum": stratum(c),
             "draft": f19.plain(c.get("label") or "")} for i, c in enumerate(picked, 1)]


def order_for(items: list[dict], reader: str, seed: int = SEED) -> list[dict]:
    mixed = list(items)
    random.Random(f"{seed}-{reader}").shuffle(mixed)
    return mixed


# ----------------------------------------------------------------------------------------------------------------------
# Lembar pembaca


def styles():
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    return {"bold": Font(bold=True), "wrap": Alignment(wrap_text=True, vertical="center"),
            "head": PatternFill("solid", start_color="D9D9D9"), "answer": PatternFill("solid", start_color="FFF8DC"),
            "thin": Border(bottom=Side(style="thin", color="BFBFBF")), "jawa": Font(name="Javanese Text", size=12),
            "centre": Alignment(wrap_text=True, vertical="center", horizontal="center")}


def help_sheet(ws, lines: list, who: str, st: dict) -> None:
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 34, 110
    row = 1
    for text, style in lines:
        if style == "head" and text == "Pemeriksa":
            ws.cell(row, 1, text).font = st["bold"]
            for label in (who, "Tanggal", "Kemampuan membaca aksara Jawa"):
                row += 1
                ws.cell(row, 1, label)
                ws.cell(row, 2).fill = st["answer"]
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


def crop_picture(image: str):
    from PIL import Image

    with Image.open(FRESH / "images" / image) as img:
        return na.fit(img.convert("RGB"), na.IMG_W, 110)


def header(ws, names: list[str], widths: list[int], st: dict) -> None:
    from openpyxl.utils import get_column_letter as col

    for c, (name, width) in enumerate(zip(names, widths), 1):
        cell = ws.cell(1, c, name)
        cell.font, cell.fill, cell.alignment = st["bold"], st["head"], st["centre"]
        ws.column_dimensions[col(c)].width = width
    ws.row_dimensions[1].height = 34
    ws.freeze_panes = "A2"


def choices(ws, column: int, options: tuple, last: int) -> None:
    from openpyxl.utils import get_column_letter as col
    from openpyxl.worksheet.datavalidation import DataValidation

    dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True, showErrorMessage=True,
                        errorTitle="Pilihan", error="Pilih salah satu dari daftar.")
    ws.add_data_validation(dv)
    dv.add(f"{col(column)}2:{col(column)}{max(last, 2)}")


def write_reader_book(path: Path, items: list[dict], reader: str) -> dict:
    """Berkas satu pembaca: hanya citra. Lembar tersembunyi memetakan ID ke nama citra, TANPA status saringan dan tanpa draf."""
    from openpyxl import Workbook
    from openpyxl.utils import get_column_letter as col

    wb, st = Workbook(), styles()
    ws = wb.active
    ws.title = SHEET_HELP
    help_sheet(ws, HELP, f"Nama pembaca ({reader})", st)
    ws = wb.create_sheet(SHEET_LINES)
    header(ws, ["No", "Citra potongan", "Jenis potongan", "Alasan (wajib bila bukan baris aksara utuh)", "Transkripsi aksara (dari citra)", "Catatan", "ID"],
           [5, 110, 27, 34, 60, 24, 8], st)
    keep = []
    for i, item in enumerate(items, 2):
        picture = crop_picture(item["image"])
        img = na.as_excel_image(picture)
        keep.append(img)
        ws.add_image(img, f"{col(B_IMG)}{i}")
        ws.row_dimensions[i].height = max(40, picture.height * 0.75 + 6)
        for c in range(1, B_ID + 1):
            cell = ws.cell(i, c, {B_NO: i - 1, B_ID: item["id"]}.get(c))
            cell.alignment, cell.border = st["wrap"], st["thin"]
            if c in (B_KIND, B_REASON, B_TEXT, B_NOTE):
                cell.fill = st["answer"]
            if c == B_TEXT:
                cell.font = st["jawa"]
    choices(ws, B_KIND, KINDS, len(items) + 1)
    ws = wb.create_sheet(SHEET_MAP)
    ws.sheet_state = "hidden"
    ws.append(["id", "citra", "pembaca"])
    for item in items:
        ws.append([item["id"], item["image"], reader])
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return {"reader": reader, "lines": len(items), "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)}


def build() -> dict:
    items = sample()
    out = {"seed": SEED, "sizes": dict(Counter(i["stratum"] for i in items)), "excluded_seen_before": len(seen_before()),
           "pages": len({i["page"] for i in items}), "books": [write_reader_book(BOOKS[r], order_for(items, r), r) for r in READERS]}
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Membaca berkas terisi


def read_reader_book(path: Path) -> dict:
    from openpyxl import load_workbook

    wb = load_workbook(path)
    images = {na.clean(a): na.clean(b) for a, b, *_ in wb[SHEET_MAP].iter_rows(min_row=2, max_col=3, values_only=True) if a}
    rows = {}
    for row in wb[SHEET_LINES].iter_rows(min_row=2, max_col=B_ID, values_only=True):
        if row[B_ID - 1] is None:
            continue
        ident = na.clean(row[B_ID - 1])
        rows[ident] = {"id": ident, "image": images[ident], "kind": na.clean(row[B_KIND - 1]), "reason": na.clean(row[B_REASON - 1]),
                       "text": f19.plain(na.clean(row[B_TEXT - 1])), "note": na.clean(row[B_NOTE - 1])}
    head = {na.clean(a): na.clean(b) for a, b in wb[SHEET_HELP].iter_rows(max_col=2, values_only=True) if a}
    name = next((v for k, v in head.items() if k.startswith("Nama pembaca")), "")
    return {"rows": rows, "reader": {"name": name, "date": head.get("Tanggal", ""), "skill": head.get("Kemampuan membaca aksara Jawa", "")}}


def is_text(row: dict) -> bool:
    return row["kind"] in TEXT_KINDS and bool(row["text"])


def reader_agreement(a: dict, b: dict) -> dict:
    """Kesepakatan SEBELUM adjudikasi: jenis potongan (kappa) dan transkripsi (CER antar-pembaca atas rata-rata panjang)."""
    ids = sorted(set(a) & set(b))
    kinds = na.agreement({i: a[i]["kind"] for i in ids}, {i: b[i]["kind"] for i in ids})
    both = [i for i in ids if is_text(a[i]) and is_text(b[i])]
    edits = sum(Levenshtein.distance(a[i]["text"], b[i]["text"]) for i in both)
    length = sum((len(a[i]["text"]) + len(b[i]["text"])) / 2 for i in both)
    return {"crops": len(ids), "kind": kinds, "lines_transcribed_by_both": len(both),
            "identical_transcriptions": sum(a[i]["text"] == b[i]["text"] for i in both),
            "reader_cer": edits / length if length else None,
            "to_adjudicate": [i for i in ids if differ(a[i], b[i])]}


def differ(x: dict, y: dict) -> bool:
    """Perlu adjudikasi: jenis berbeda di batas teks / bukan teks, atau teksnya berbeda. Dua jenis bukan-teks yang berbeda juga."""
    if is_text(x) and is_text(y):
        return x["text"] != y["text"]
    if not x["kind"] or not y["kind"]:
        return True
    return x["kind"] != y["kind"] or (x["kind"] in TEXT_KINDS and (bool(x["text"]) != bool(y["text"])))


def write_adjudication(path: Path, a: dict, b: dict, ids: list[str]) -> dict:
    from openpyxl import Workbook
    from openpyxl.utils import get_column_letter as col

    wb, st = Workbook(), styles()
    ws = wb.active
    ws.title = SHEET_HELP
    help_sheet(ws, [
        ("Adjudikasi transkripsi buta", "title"),
        ("Lembar 'Adjudikasi' hanya memuat potongan yang jawaban kedua pembacanya berbeda. Untuk tiap baris, lihat citranya lalu pilih "
         "'Putusan': A atau B bila salah satu transkripsi persis sesuai citra, 'Label lain' bila keduanya keliru (tulis labelnya di "
         "'Label akhir'), atau salah satu dari dua pilihan bukan-baris.", None),
        ("'Alasan' wajib diisi: apa yang membedakan kedua jawaban dan mengapa putusannya begitu.", None),
        ("", None),
        ("Pemeriksa", "head"),
    ], "Nama adjudikator", st)
    ws = wb.create_sheet(SHEET_LINES)
    header(ws, ["No", "Citra potongan", "Jenis (A)", "Jenis (B)", "Transkripsi A", "Transkripsi B", "Putusan", "Label akhir (bila 'Label lain')",
                "Alasan", "ID"], [5, 110, 20, 20, 48, 48, 16, 48, 34, 8], st)
    keep = []
    for i, ident in enumerate(ids, 2):
        picture = crop_picture(a[ident]["image"])
        img = na.as_excel_image(picture)
        keep.append(img)
        ws.add_image(img, f"{col(A_IMG)}{i}")
        ws.row_dimensions[i].height = max(40, picture.height * 0.75 + 6)
        values = {A_NO: i - 1, A_KIND_A: a[ident]["kind"], A_KIND_B: b[ident]["kind"], A_TEXT_A: a[ident]["text"], A_TEXT_B: b[ident]["text"],
                  A_ID: ident}
        for c in range(1, A_ID + 1):
            cell = ws.cell(i, c, values.get(c))
            cell.alignment, cell.border = st["wrap"], st["thin"]
            if c in (A_VERDICT, A_FINAL, A_REASON):
                cell.fill = st["answer"]
            if c in (A_TEXT_A, A_TEXT_B, A_FINAL):
                cell.font = st["jawa"]
    choices(ws, A_VERDICT, VERDICTS, len(ids) + 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return {"lines": len(ids)}


def read_adjudication(path: Path) -> dict:
    from openpyxl import load_workbook

    wb = load_workbook(path)
    rows = {}
    for row in wb[SHEET_LINES].iter_rows(min_row=2, max_col=A_ID, values_only=True):
        if row[A_ID - 1] is None:
            continue
        ident = na.clean(row[A_ID - 1])
        rows[ident] = {"verdict": na.clean(row[A_VERDICT - 1]), "text": f19.plain(na.clean(row[A_FINAL - 1])), "reason": na.clean(row[A_REASON - 1])}
    head = {na.clean(x): na.clean(y) for x, y in wb[SHEET_HELP].iter_rows(max_col=2, values_only=True) if x}
    return {"rows": rows, "adjudicator": {"name": head.get("Nama adjudikator", ""), "date": head.get("Tanggal", "")}}


def compare(path_a: str, path_b: str, target: Path = ADJ) -> dict:
    a, b = read_reader_book(Path(path_a)), read_reader_book(Path(path_b))
    out = {"readers": {"A": a["reader"], "B": b["reader"]}, "agreement": reader_agreement(a["rows"], b["rows"])}
    out["adjudication"] = write_adjudication(target, a["rows"], b["rows"], out["agreement"]["to_adjudicate"])
    # Di samping lembar adjudikasi (bawaan: out/audit), supaya test dengan folder sementara tidak menulis ke out/audit.
    (Path(target).parent / "blind_agreement.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Label akhir dan analisis


def final_label(x: dict, y: dict, verdict: dict | None) -> dict:
    """Label akhir satu potongan: {'kind': 'line' | 'not text' | 'unresolved', 'text', 'source'}."""
    if not differ(x, y):
        if is_text(x):
            return {"kind": "line", "text": x["text"], "source": "both readers"}
        return {"kind": "not text", "text": "", "source": "both readers", "why": x["kind"]}
    v = (verdict or {}).get("verdict", "")
    if v in ("A", "B"):
        chosen = x if v == "A" else y
        if is_text(chosen):
            return {"kind": "line", "text": chosen["text"], "source": f"adjudication (reader {v})"}
        if chosen["kind"] and chosen["kind"] not in TEXT_KINDS:
            return {"kind": "not text", "text": "", "source": f"adjudication (reader {v})", "why": chosen["kind"]}
    if v == "Label lain" and verdict["text"]:
        return {"kind": "line", "text": verdict["text"], "source": "adjudication (new label)"}
    if v in VERDICTS[3:]:
        return {"kind": "not text", "text": "", "source": "adjudication", "why": v}
    return {"kind": "unresolved", "text": "", "source": ""}


def weighted_cer(rows: list[dict]) -> float:
    return sum(r["weight"] * r["edits"] for r in rows) / sum(r["weight"] * len(r["ref"]) for r in rows)


def tallies(runs: dict, seeds, key: str) -> dict:
    out = {}
    for s in seeds:
        out[s] = {}
        for r in runs[s]:
            acc = out[s].setdefault(r[key], [0.0, 0.0])
            acc[0] += r["weight"] * r["edits"]
            acc[1] += r["weight"] * len(r["ref"])
    return out


def weighted_effect(a: dict, b: dict, seeds=f19.SEEDS, resamples: int = RESAMPLES) -> dict:
    """Selisih CER berbobot lapis a - b per seed; kriteria fase 12 atas bootstrap halaman; SK terbitan dan hierarkis di sampingnya."""
    diffs = [weighted_cer(a[s]) - weighted_cer(b[s]) for s in seeds]
    out = {"diff_per_seed": diffs, "mean_diff": statistics.mean(diffs), "lines": len(a[seeds[0]])}
    for name, key, nested in (("ci95_pages", "page", False), ("ci95_issues", "issue", False), ("ci95_hier", "page", True)):
        ta, tb = tallies(a, seeds, key), tallies(b, seeds, key)
        clusters = sorted(ta[seeds[0]])
        rng, boots = random.Random(0), []
        for _ in range(resamples):
            used = rng.choices(list(seeds), k=len(seeds)) if nested else seeds
            draw = rng.choices(clusters, k=len(clusters))
            vals = [sum(ta[s][c][0] for c in draw) / sum(ta[s][c][1] for c in draw)
                    - sum(tb[s][c][0] for c in draw) / sum(tb[s][c][1] for c in draw) for s in used]
            boots.append(sum(vals) / len(vals))
        boots.sort()
        out[name] = [boots[int(0.025 * resamples)], boots[int(0.975 * resamples) - 1]]
    same_sign = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
    out["established"] = same_sign and (out["ci95_pages"][0] > 0 or out["ci95_pages"][1] < 0)
    out["pages"], out["issues"] = len({r["page"] for r in a[seeds[0]]}), len({r["issue"] for r in a[seeds[0]]})
    return out


def population() -> dict[str, int]:
    return dict(Counter(stratum(c) for c in crops()))


def analyze(items: list[dict], a: dict, b: dict, adj: dict, reads: dict[str, dict[str, str]] | None = None,
            sizes: dict[str, int] | None = None, resamples: int = RESAMPLES) -> dict:
    """items: sampel (id, image, page, stratum, draft). a, b: jawaban pembaca per id. adj: putusan per id."""
    sizes = population() if sizes is None else sizes
    models = [f19.OFFICIAL] + [f"{arm}_s{s}" for arm in ("ft", "ftctrl") for s in f19.SEEDS]
    reads = reads or {m: f19.readings(m) for m in models}
    drawn = Counter(i["stratum"] for i in items)
    final = {i["id"]: final_label(a[i["id"]], b[i["id"]], adj.get(i["id"])) for i in items}
    lines = [dict(i, truth=final[i["id"]]["text"], weight=sizes[i["stratum"]] / drawn[i["stratum"]]) for i in items if final[i["id"]]["kind"] == "line"]

    def score(model: str, name: str | None = None) -> list[dict]:
        return [{"page": i["page"], "issue": f19.issue_of(i["page"]), "ref": i["truth"], "weight": i["weight"],
                 "edits": Levenshtein.distance(i["truth"], f19.plain(reads[model][i["image"]]))} for i in lines if name in (None, i["stratum"])]

    out = {"crops": len(items), "drawn": dict(drawn), "population": sizes, "resamples": resamples,
           "kinds": dict(Counter(final[i["id"]]["kind"] for i in items)),
           "kinds_by_stratum": {s: dict(Counter(final[i["id"]]["kind"] for i in items if i["stratum"] == s)) for s in drawn},
           "label_source": dict(Counter(final[i["id"]]["source"] for i in items if final[i["id"]]["kind"] == "line")),
           "gold_lines": len(lines), "gold_chars": sum(len(i["truth"]) for i in lines), "cer": {}, "effects": {}, "aligner_label": {}}
    for name in (None, *sorted(drawn)):
        key = name or "weighted, all strata"
        if not score(f19.OFFICIAL, name):
            continue
        out["cer"][key] = {"lines": len(score(f19.OFFICIAL, name)), f19.OFFICIAL: weighted_cer(score(f19.OFFICIAL, name)),
                           "ft": [weighted_cer(score(f"ft_s{s}", name)) for s in f19.SEEDS],
                           "ftctrl": [weighted_cer(score(f"ftctrl_s{s}", name)) for s in f19.SEEDS]}
        ft = {s: score(f"ft_s{s}", name) for s in f19.SEEDS}
        ctrl = {s: score(f"ftctrl_s{s}", name) for s in f19.SEEDS}
        out["effects"][f"ft - ftctrl ({key})"] = weighted_effect(ft, ctrl, resamples=resamples)
        drafted = [i for i in lines if i["draft"] and name in (None, i["stratum"])]
        if drafted:
            out["aligner_label"][key] = {
                "lines": len(drafted), "exact": sum(i["draft"] == i["truth"] for i in drafted) / len(drafted),
                "cer": sum(i["weight"] * Levenshtein.distance(i["truth"], i["draft"]) for i in drafted) / sum(i["weight"] * len(i["truth"]) for i in drafted)}
    return out


def load(path_a: str, path_b: str, path_adj: str) -> tuple[list[dict], dict, dict, dict]:
    a, b, adj = read_reader_book(Path(path_a)), read_reader_book(Path(path_b)), read_adjudication(Path(path_adj))
    by_id = {i["id"]: i for i in sample()}
    missing = set(by_id) ^ set(a["rows"]) | set(by_id) ^ set(b["rows"])
    if missing or any(by_id[k]["image"] != a["rows"][k]["image"] for k in by_id):
        raise SystemExit(f"berkas pembaca tidak cocok dengan sampel seed {SEED}: {sorted(missing)[:5]}")
    return list(by_id.values()), a, b, adj


def read(path_a: str, path_b: str, path_adj: str) -> dict:
    items, a, b, adj = load(path_a, path_b, path_adj)
    out = analyze(items, a["rows"], b["rows"], adj["rows"])
    out["readers"], out["adjudicator"] = {"A": a["reader"], "B": b["reader"]}, adj["adjudicator"]
    out["agreement_before_adjudication"] = {k: v for k, v in reader_agreement(a["rows"], b["rows"]).items() if k != "to_adjudicate"}
    out["adjudicated"] = len(adj["rows"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "blind_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "blind_summary.md").write_text(markdown(out), encoding="utf-8")
    print(markdown(out))
    return out


def export(path_a: str, path_b: str, path_adj: str, target: Path = EXPORT) -> dict:
    items, a, b, adj = load(path_a, path_b, path_adj)
    fields = ["image_path", "filter_status", "kind", "label_source", "reader_a_text", "reader_b_text", "final_text"]
    with target.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for i in sorted(items, key=lambda i: i["image"]):
            final = final_label(a["rows"][i["id"]], b["rows"][i["id"]], adj["rows"].get(i["id"]))
            w.writerow({"image_path": f"fresh/images/{i['image']}", "filter_status": i["status"], "kind": final["kind"], "label_source": final["source"],
                        "reader_a_text": a["rows"][i["id"]]["text"], "reader_b_text": b["rows"][i["id"]]["text"], "final_text": final["text"]})
    return {"rows": len(items), "path": str(target)}


def draft_answers(items: list[dict]) -> dict:
    """Jawaban pengganti: potongan yang punya draf penyelaras 'dijawab' dengan draf itu. Tidak ada pembaca yang terlibat."""
    return {i["id"]: {"id": i["id"], "image": i["image"], "kind": KINDS[0] if i["draft"] else "", "reason": "", "text": i["draft"], "note": ""}
            for i in items}


def draft_preview(items: list[dict] | None = None, reads: dict | None = None, sizes: dict | None = None,
                  resamples: int = RESAMPLES, target: Path | None = DRAFT) -> dict:
    """Analisis SEMENTARA, di luar aturan (b): sampel dan analisis yang sama, tetapi label = draf penyelaras (potongan transkripsi
    Wikisource), bukan transkripsi buta. Menjawab 'berapa selisihnya BILA kedua pembaca menyalin sama dengan draf'. Potongan
    tanpa draf tidak dinilai. Draf lapis yang ditolak sering salah, jadi yang dibaca selisih berpasangan, bukan CER mutlaknya."""
    items = sample() if items is None else items
    ans = draft_answers(items)
    full = analyze(items, ans, ans, {}, reads, sizes, resamples)
    out = {"labels": "aligner drafts as stand-in labels; NOT reader transcriptions (the blind double transcription is not done)",
           "crops": full["crops"], "drawn": full["drawn"], "population": full["population"], "resamples": resamples,
           "status_in_sample": dict(Counter(i["status"] for i in items)),
           "scored_by_status": dict(Counter(i["status"] for i in items if i["draft"])),
           "scored_by_stratum": dict(Counter(i["stratum"] for i in items if i["draft"])),
           "lines": full["gold_lines"], "chars": full["gold_chars"], "without_draft": full["kinds"].get("unresolved", 0),
           "cer": full["cer"], "effects": full["effects"]}
    if target is not None:
        target.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        target.with_suffix(".md").write_text(draft_markdown(out), encoding="utf-8")
        print(draft_markdown(out))
    return out


def draft_markdown(out: dict) -> str:
    pct = lambda x: f"{100 * x:.2f}"  # noqa: E731
    ci = lambda x: f"[{100 * x[0]:+.2f}, {100 * x[1]:+.2f}]"  # noqa: E731
    lines = ["# Sampel transkripsi buta dengan draf penyelaras sebagai label pengganti (fase 19, analisis sementara)", "",
             "BUKAN hasil transkripsi buta: tidak ada pembaca yang mengisi lembar. Label = draf penyelaras (potongan transkripsi Wikisource).",
             "Draf lapis yang ditolak sering salah, jadi CER mutlak di bawah ini bukan taksiran mutu model; yang dibaca selisih berpasangan.", "",
             f"{out['crops']} potongan ({out['drawn']}), populasi {out['population']}; dinilai {out['lines']} potongan berdraf "
             f"({out['scored_by_stratum']}; status {out['scored_by_status']}), {out['chars']} karakter; tanpa draf {out['without_draft']}.", "",
             "| kelompok | baris | resmi | ft (seed 1/2/3) | ftctrl (seed 1/2/3) |", "|---|---|---|---|---|"]
    for key, c in out["cer"].items():
        lines.append(f"| {key} | {c['lines']} | {pct(c[f19.OFFICIAL])} | {' / '.join(map(pct, c['ft']))} | {' / '.join(map(pct, c['ftctrl']))} |")
    lines += ["", "| selisih | per seed (poin) | rata-rata | SK halaman | SK terbitan | SK hierarkis | kriteria tiga seed |", "|---|---|---|---|---|---|---|"]
    for key, e in out["effects"].items():
        lines.append(f"| {key} | {' / '.join(f'{100 * d:+.2f}' for d in e['diff_per_seed'])} | {100 * e['mean_diff']:+.2f} | {ci(e['ci95_pages'])} | "
                     f"{ci(e['ci95_issues'])} | {ci(e['ci95_hier'])} | {'ya' if e['established'] else 'tidak'} |")
    return "\n".join(lines) + "\n"


def markdown(out: dict) -> str:
    pct = lambda x: f"{100 * x:.2f}"  # noqa: E731
    lines = ["# Transkripsi buta ganda set segar Kajawen (fase 19)", "",
             f"{out['crops']} potongan ({out['drawn']}), populasi {out['population']}; jenis akhir {out['kinds']}; baris berlabel akhir "
             f"{out['gold_lines']} ({out['gold_chars']} karakter); sumber label {out['label_source']}.", ""]
    if "agreement_before_adjudication" in out:
        g = out["agreement_before_adjudication"]
        lines += [f"Sebelum adjudikasi: jenis potongan sama pada {g['kind'].get('agree')} dari {g['kind'].get('items')} (kappa "
                  f"{g['kind'].get('kappa', float('nan')):.2f}); {g['lines_transcribed_by_both']} baris disalin keduanya, "
                  f"{g['identical_transcriptions']} persis sama, CER antar-pembaca "
                  f"{pct(g['reader_cer']) if g['reader_cer'] is not None else '-'}%. Diadjudikasi: {out.get('adjudicated')}.", ""]
    lines += ["| kelompok | baris | resmi | ft (seed 1/2/3) | ftctrl (seed 1/2/3) |", "|---|---|---|---|---|"]
    for key, c in out["cer"].items():
        lines.append(f"| {key} | {c['lines']} | {pct(c[f19.OFFICIAL])} | {' / '.join(map(pct, c['ft']))} | {' / '.join(map(pct, c['ftctrl']))} |")
    lines += ["", "| selisih | per seed (poin) | rata-rata | SK halaman | SK terbitan | SK hierarkis | terbukti |", "|---|---|---|---|---|---|---|"]
    ci = lambda x: f"[{100 * x[0]:+.2f}, {100 * x[1]:+.2f}]"  # noqa: E731
    for key, e in out["effects"].items():
        lines.append(f"| {key} | {' / '.join(f'{100 * d:+.2f}' for d in e['diff_per_seed'])} | {100 * e['mean_diff']:+.2f} | {ci(e['ci95_pages'])} | "
                     f"{ci(e['ci95_issues'])} | {ci(e['ci95_hier'])} | {'ya' if e['established'] else 'tidak'} |")
    lines += ["", "| label penyelaras lawan label akhir | baris | persis | CER |", "|---|---|---|---|"]
    lines += [f"| {key} | {q['lines']} | {pct(q['exact'])}% | {pct(q['cer'])}% |" for key, q in out["aligner_label"].items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    commands = {"build": build, "compare": compare, "read": read, "export": export, "draft": draft_preview}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    result = commands[sys.argv[1]](*sys.argv[2:])
    if sys.argv[1] == "export":
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
