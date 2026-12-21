"""Fase 17: lembar audit manusia di notebooks/nb_audit.py (sampel, berkas Excel bolak-balik, ringkasan)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.insert(0, str(ROOT))

import nb_audit as na  # noqa: E402

KA, GA, NA_ = "ꦏ", "ꦒ", "ꦤ"


def rows(pages: dict[str, int]) -> list[dict]:
    return [{"image_path": f"images/{p}_l{i:03d}.png", "text": KA * (i + 1), "source_id": p} for p, n in pages.items() for i in range(n)]


def test_sample_takes_per_page_lines_and_all_of_a_short_page():
    data = rows({"p1": 10, "p2": 3, "p3": 7})
    picked = na.sample_lines(data, 5)
    assert [sum(r["source_id"] == p for r in picked) for p in ("p1", "p2", "p3")] == [5, 3, 5]
    assert picked == na.sample_lines(list(reversed(data)), 5)  # tidak bergantung urutan masukan
    assert picked != na.sample_lines(data, 5, seed=1)
    assert len({r["image_path"] for r in picked}) == len(picked)


def test_page_sample_hides_page_numbers_and_keeps_lines_of_one_page():
    data = rows({f"nusaaksara_hal_{i}": 6 for i in range(12)})
    items = na.page_sample(data, per_page=4)
    assert [i["id"] for i in items] == [f"H{k:03d}" for k in range(1, 13)]
    assert [i["page"] for i in items] != sorted(i["page"] for i in items)
    for item in items:
        assert len(item["images"]) == 4 and all(Path(p).name.startswith(item["page"] + "_l") for p in item["images"])
    assert items == na.page_sample(data, per_page=4)


def test_choice_lists_have_no_comma():
    """Excel memisah butir daftar pilihan pada koma."""
    for values in (na.OK_CHOICES, na.PROBLEMS, na.KIND_CHOICES, na.SKILL):
        assert not any("," in v for v in values) and len(",".join(values)) < 255


def line(ok, label=KA * 10, page="p1", wrong=None, fixed="", ident=None, problem=""):
    return {"set": "segar", "id": ident or f"{page}-{id(object())}", "page": page, "label": label, "ok": ok, "problem": problem, "wrong": wrong, "fixed": fixed}


def test_label_summary_counts_rates_and_character_noise():
    data = [line("Ya"), line("Ya", page="p2"), line("Tidak", wrong=2, problem=na.PROBLEMS[0]), line("Tidak", page="p2"), line("Ragu"), line("")]
    s = na.label_summary(data, resamples=200)
    assert (s["lines"], s["judged"], s["blank"], s["yes"], s["no"], s["unsure"], s["pages"]) == (6, 5, 1, 2, 2, 1, 2)
    assert s["line_error_rate"] == pytest.approx(2 / 5) and s["line_error_rate_unsure_as_wrong"] == pytest.approx(3 / 5)
    assert s["problems"] == {na.PROBLEMS[0]: 1, "(tidak diisi)": 1}
    # derau karakter: baris Ya (0 salah) dan baris Tidak yang jumlahnya diisi; Ragu dan Tidak tanpa jumlah tidak ikut
    assert s["char_noise"] == pytest.approx(2 / 30) and s["char_noise_lines"] == 3 and s["no_without_count"] == 1
    lo, hi = s["line_error_rate_ci95_pages"]
    assert 0 <= lo <= s["line_error_rate"] <= hi <= 1
    assert "label_cer" not in s


def test_label_summary_rescores_the_model_on_corrected_labels():
    old, true = KA * 9 + GA, KA * 10
    data = [line("Ya", ident="a"), line("Tidak", label=old, fixed=true, ident="b", wrong=1), line("Tidak", label=old, ident="c", wrong=1)]
    hyps = {"a": KA * 10, "b": KA * 5 + " " + KA * 5, "c": KA * 10}
    s = na.label_summary(data, hyps, resamples=100)
    assert s["fixed_given"] == 1 and s["label_cer_lines"] == 2  # baris c tanpa pembetulan tidak ikut
    assert s["label_cer"] == pytest.approx(1 / 20)
    assert s["model_cer_old_labels"] == pytest.approx(1 / 20) and s["model_cer_fixed_labels"] == 0  # spasi keluaran dibuang
    assert s["model_cer_lines"] == 2


def test_empty_sheet_gives_counts_only():
    s = na.label_summary([line(""), line("")])
    assert s["judged"] == 0 and "line_error_rate" not in s


def test_agreement_is_percent_and_cohen_kappa():
    first = {"a": "cetak", "b": "cetak", "c": "tulisan tangan", "d": "tulisan tangan", "x": "cetak"}
    second = {"a": "cetak", "b": "tulisan tangan", "c": "tulisan tangan", "d": "tulisan tangan", "y": "cetak"}
    a = na.agreement(first, second)
    assert (a["items"], a["agree"], a["differ"]) == (4, 3, ["b"])
    assert a["kappa"] == pytest.approx((0.75 - 0.5) / 0.5)
    assert na.agreement({}, second) == {"items": 0}
    assert na.agreement({"a": "cetak"}, {"a": "cetak"})["kappa"] == 1.0


def test_page_summary_ignores_unsure_and_blank_pages():
    current = {"h1": "cetak", "h2": "cetak", "h3": "tulisan tangan", "h4": "tulisan tangan"}
    s = na.page_summary({"h1": "cetak", "h2": "tulisan tangan", "h3": "ragu", "h4": ""}, current)
    assert (s["decided"], s["unsure"], s["blank"], s["printed"], s["handwritten"]) == (2, ["h3"], 1, 1, 1)
    assert s["against_current"]["differ"] == ["h2"] and s["against_current"]["items"] == 2


def test_workbook_round_trip(tmp_path):
    pytest.importorskip("openpyxl")  # hanya dipasang di lingkungan yang membuat lembar audit
    from openpyxl import load_workbook
    from PIL import Image, ImageDraw

    def picture(name):
        img = Image.new("L", (400, 60), 255)
        ImageDraw.Draw(img).rectangle((20, 20, 380, 40), fill=0)
        img.save(tmp_path / name)
        return tmp_path / name

    labels = [{"set": s, "id": f"{s}{i}.png", "page": f"{s}_p{i % 2}", "label": KA + GA + NA_ * i, "path": picture(f"{s}{i}.png")}
              for s in ("segar", "dev") for i in range(1, 4)]
    pages = [{"id": f"H{i:03d}", "page": f"nusaaksara_hal_{i}", "paths": [picture(f"n{i}.png")]} for i in range(1, 4)]
    book = tmp_path / "audit.xlsx"
    assert na.write_workbook(book, labels, pages, latin=lambda t: "latin") == {"labels": 6, "pages": 3}

    wb = load_workbook(book)
    assert wb.sheetnames == [na.SHEET_HELP, na.SHEET_LABELS, na.SHEET_PAGES, na.SHEET_SUMMARY, na.SHEET_MAP]
    assert wb[na.SHEET_MAP].sheet_state == "hidden"
    assert len(wb[na.SHEET_LABELS]._images) == 6 and len(wb[na.SHEET_PAGES]._images) == 3
    # lembar halaman tidak memuat pemilahan apa pun dan tidak memuat nomor halaman
    shown = [str(c.value) for row in wb[na.SHEET_PAGES].iter_rows(min_row=2) for c in row if c.value is not None]
    assert not any("cetak" in v or "tangan" in v or "hal_" in v for v in shown)

    empty = na.read_workbook(book)
    assert all(r["ok"] == "" for r in empty["labels"]) and set(empty["pages"].values()) == {""}

    ws = wb[na.SHEET_LABELS]
    ws.cell(2, na.L_OK, "Ya")
    ws.cell(3, na.L_OK, "tidak")
    ws.cell(3, na.L_WRONG, 2)
    ws.cell(3, na.L_PROBLEM, na.PROBLEMS[1])
    ws.cell(3, na.L_FIXED, KA + " " + GA)
    ws.cell(4, na.L_OK, "Ragu")
    wb[na.SHEET_PAGES].cell(2, na.P_KIND, "cetak")
    wb[na.SHEET_PAGES].cell(3, na.P_KIND, "Tulisan tangan ")
    wb[na.SHEET_HELP]["B5"] = "Pemeriksa Uji"
    wb.save(book)

    filled = na.read_workbook(book)
    assert filled["checker"]["name"] == "Pemeriksa Uji"
    first, second, third = filled["labels"][:3]
    assert (first["ok"], first["set"], first["id"], first["page"], first["label"]) == ("Ya", "segar", "segar1.png", "segar_p1", KA + GA + NA_)
    assert (second["ok"], second["wrong"], second["problem"], second["fixed"]) == ("Tidak", 2, na.PROBLEMS[1], KA + GA)
    assert third["ok"] == "Ragu" and filled["labels"][3]["ok"] == ""
    assert filled["pages"] == {"nusaaksara_hal_1": "cetak", "nusaaksara_hal_2": "tulisan tangan", "nusaaksara_hal_3": ""}
    summary = na.label_summary(filled["labels"], resamples=50)
    assert (summary["yes"], summary["no"], summary["unsure"], summary["blank"]) == (1, 1, 1, 3)

    out = na.export(str(book), tmp_path / "audit_labels.tsv")
    assert out["verdicts"] == {"match": 1, "differ": 1, "undecided": 1, "not judged": 3}
    released = (tmp_path / "audit_labels.tsv").read_text(encoding="utf-8").splitlines()
    assert released[0].split("\t") == ["image_path", "set", "verdict", "problem", "corrected_text"]
    assert released[1].split("\t") == ["fresh/images/segar1.png", "fresh", "match", "", ""]
    assert released[2].split("\t") == ["fresh/images/segar2.png", "fresh", "differ", "wrong letter or sign", KA + GA]
    assert released[4].split("\t")[:3] == ["images/dev1.png", "development", "not judged"]
