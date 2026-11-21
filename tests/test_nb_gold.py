"""Fase 18: subset emas Kajawen di notebooks/nb_gold.py (sampel sebelum saringan, label akhir, ringkasan)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.insert(0, str(ROOT))

import nb_gold as ng  # noqa: E402

KA, GA, NA_ = "ꦏ", "ꦒ", "ꦤ"


def crops(n: int = 40) -> list[dict]:
    return [{"page": f"p{i % 4}", "image": f"p{i % 4}/p{i % 4}_c{i % 2}_l{i:03d}.png", "col": i % 2, "idx": i, "status": "kept" if i % 3 else "no_match",
             "label": None if i % 3 == 0 else KA * (i + 1)} for i in range(n)]


def test_sample_is_drawn_from_every_status_and_does_not_depend_on_input_order():
    data = crops()
    picked = ng.sample(data, 12)
    assert len(picked) == 12 and len({c["image"] for c in picked}) == 12
    assert picked == ng.sample(list(reversed(data)), 12) and picked != ng.sample(data, 12, seed=3)
    assert {c["status"] for c in picked} == {"kept", "no_match"}  # sampel diambil sebelum saringan
    assert picked == sorted(picked, key=lambda c: (c["page"], c["col"], c["idx"]))
    assert len(ng.sample(data, 100)) == len(data)


def test_neighbours_are_the_drafts_before_and_after_in_the_same_column():
    data = [{"page": "p", "image": f"p/{i}.png", "col": 0, "idx": i, "label": label} for i, label in enumerate([KA, None, GA])]
    data.append({"page": "p", "image": "p/x.png", "col": 1, "idx": 0, "label": NA_})
    around = ng.neighbours(data)
    assert around["p/0.png"] == ("", "") and around["p/1.png"] == (KA, GA) and around["p/2.png"] == ("", "")
    assert around["p/x.png"] == ("", "")


def row(kind=ng.KINDS[0], ok="Ya", gold="", draft=KA * 10, status="kept", page="p1", ident="a"):
    return {"id": ident, "page": page, "status": status, "kind": kind, "ok": ok, "gold": gold, "draft": draft}


def test_final_label_prefers_the_typed_label_and_needs_a_confirmed_draft_otherwise():
    assert ng.final_label(row()) == KA * 10
    assert ng.final_label(row(ok="Tidak", gold=GA * 3)) == GA * 3
    assert ng.final_label(row(ok="Ya", gold=GA * 3)) == GA * 3
    assert ng.final_label(row(ok="Tidak")) is None and ng.final_label(row(ok="")) is None
    assert ng.final_label(row(ok="Tidak ada draf", draft="", gold=NA_)) == NA_
    assert ng.final_label(row(kind=ng.KINDS[1], ok="Tidak", gold=KA)) == KA
    for kind in (ng.KINDS[2], ng.KINDS[3], ""):
        assert ng.final_label(row(kind=kind, gold=KA)) is None


def test_plain_drops_spaces_and_zero_width_separators():
    assert ng.plain(f" {KA}​{GA} \n{NA_}‌") == KA + GA + NA_


def test_summary_scores_the_model_and_the_drafts_on_gold_lines_only():
    rows = [row(ident="a"), row(ident="b", ok="Tidak", gold=KA * 8 + GA * 2, page="p2"), row(ident="c", kind=ng.KINDS[2]),
            row(ident="d", ok="Tidak"), row(ident="e", ok="Tidak ada draf", draft="", gold=NA_ * 5)]
    hyps = {"a": KA * 10, "b": f"{KA * 4} {KA * 6}", "c": "x", "e": NA_ * 4}
    s = ng.summary(rows, hyps, resamples=100)
    assert (s["crops"], s["gold_lines"], s["gold_chars"], s["text_lines_without_label"]) == (5, 3, 25, 1)
    assert s["kinds"] == {ng.KINDS[0]: 4, ng.KINDS[2]: 1}
    assert s["model_cer"] == pytest.approx(3 / 25) and s["model_cer_lines"] == 3  # b: 2 suntingan (spasi dibuang), e: 1
    assert s["draft_cer"] == pytest.approx(2 / 20) and s["draft_exact"] == 0.5 and s["draft_lines"] == 2
    lo, hi = s["model_cer_ci95_pages"]
    assert 0 <= lo <= hi


def test_workbook_round_trip_hides_the_filter_status(tmp_path):
    pytest.importorskip("openpyxl")
    from openpyxl import load_workbook
    from PIL import Image, ImageDraw

    def picture(name):
        img = Image.new("L", (400, 60), 255)
        ImageDraw.Draw(img).rectangle((20, 20, 380, 40), fill=0)
        img.save(tmp_path / name)
        return tmp_path / name

    items = [{"id": f"c{i}.png", "page": f"p{i % 2}", "status": "kept" if i else "free_boundary", "path": picture(f"c{i}.png"),
              "draft": KA * (i + 1) if i != 2 else "", "before": GA, "after": NA_} for i in range(4)]
    book = tmp_path / "emas.xlsx"
    assert ng.write_workbook(book, items, {"p0": KA * 30, "p1": GA * 30}) == {"lines": 4, "pages": 2}
    wb = load_workbook(book)
    assert wb.sheetnames == [ng.SHEET_HELP, ng.SHEET_LINES, ng.SHEET_TEXT, ng.SHEET_MAP] and wb[ng.SHEET_MAP].sheet_state == "hidden"
    assert len(wb[ng.SHEET_LINES]._images) == 4
    shown = [str(c.value) for name in (ng.SHEET_HELP, ng.SHEET_LINES, ng.SHEET_TEXT) for r in wb[name].iter_rows() for c in r if c.value is not None]
    assert not any("kept" in v or "free_boundary" in v for v in shown)  # status saringan tidak terlihat pemeriksa
    for values in (ng.KINDS, ng.DRAFT_OK):
        assert not any("," in v for v in values)

    ws = wb[ng.SHEET_LINES]
    ws.cell(2, ng.G_KIND, ng.KINDS[0]); ws.cell(2, ng.G_OK, "Tidak"); ws.cell(2, ng.G_GOLD, f"{KA} {GA}")
    ws.cell(3, ng.G_KIND, ng.KINDS[0]); ws.cell(3, ng.G_OK, "Ya")
    ws.cell(4, ng.G_KIND, ng.KINDS[2])
    wb.save(book)
    got = ng.read_workbook(book)["rows"]
    assert [(r["id"], r["status"], r["page"]) for r in got[:2]] == [("c0.png", "free_boundary", "p0"), ("c1.png", "kept", "p1")]
    assert [ng.final_label(r) for r in got] == [KA + GA, KA * 2, None, None]


def test_placeholder_cells_count_as_empty():
    """Keterangan dalam kurung yang ditulis pengisi di sel label atau pilihan bukan label: sel itu kosong."""
    assert ng.entered("(kosong: draf sudah sesuai)") == "" and ng.entered(" (BELUM DIISI: perlu diisi manual) ") == ""
    assert ng.entered("Ya") == "Ya" and ng.entered(None) == "" and ng.entered("ꦏ(ꦒ)") == "ꦏ(ꦒ)"
    row = {"kind": ng.KINDS[0], "ok": ng.entered("Tidak ada draf"), "gold": ng.plain(ng.entered("(BELUM DIISI: perlu diisi manual)")), "draft": ""}
    assert ng.final_label(row) is None


def test_export_writes_one_row_per_crop_with_the_final_label(tmp_path, monkeypatch):
    rows = [{"id": "a.png", "page": "p1", "status": "kept", "kind": ng.KINDS[0], "ok": "Ya", "gold": "", "draft": "ꦏꦒ"},
            {"id": "b.png", "page": "p1", "status": "free_boundary", "kind": ng.KINDS[1], "ok": "Tidak", "gold": "ꦒ", "draft": "ꦏ"},
            {"id": "c.png", "page": "p1", "status": "no_match", "kind": ng.KINDS[0], "ok": "Tidak ada draf", "gold": "", "draft": ""},
            {"id": "d.png", "page": "p1", "status": "no_match", "kind": ng.KINDS[2], "ok": "", "gold": "", "draft": ""}]
    monkeypatch.setattr(ng, "read_workbook", lambda path: {"rows": rows, "checker": {}})
    out = ng.export("x.xlsx", tmp_path / "gold.tsv")
    assert out == {"file": "gold.tsv", "crops": 4, "gold_lines": 2}
    lines = [line.split("\t") for line in (tmp_path / "gold.tsv").read_text(encoding="utf-8").splitlines()]
    assert lines[0] == ["image_path", "filter_status", "crop_kind", "label_source", "gold_text"]
    assert lines[1] == ["fresh/images/a.png", "kept", "line", "aligner label confirmed by the reader", "ꦏꦒ"]
    assert lines[2] == ["fresh/images/b.png", "free_boundary", "cut or merged line", "reader", "ꦒ"]
    assert lines[3] == ["fresh/images/c.png", "no_match", "line", "", ""]
    assert lines[4] == ["fresh/images/d.png", "no_match", "not Javanese script", "", ""]


def test_reader_overlap_compares_verdicts_of_the_two_readers(tmp_path):
    audit = tmp_path / "audit_labels.tsv"
    audit.write_text("image_path\tset\tverdict\tproblem\tcorrected_text\n"
                     "fresh/images/a.png\tfresh\tmatch\t\t\n"
                     "fresh/images/b.png\tfresh\tdiffer\tline edge\tꦒ\n"
                     "fresh/images/c.png\tfresh\tmatch\t\t\n"
                     "fresh/images/e.png\tfresh\tundecided\t\t\n", encoding="utf-8")
    row = lambda i, gold, ok="Ya": {"id": i, "page": "p", "status": "kept", "kind": ng.KINDS[0], "ok": ok, "gold": gold, "draft": "ꦏ"}  # noqa: E731
    rows = [row("a.png", ""), row("b.png", "ꦒ", "Tidak"), row("c.png", "ꦒ", "Tidak"), row("d.png", ""), row("e.png", "")]
    assert ng.reader_overlap(rows, audit) == {"lines": 4, "agree": 2, "both_accept": 1}
    assert ng.reader_overlap(rows, tmp_path / "tidak_ada.tsv") == {"lines": 0}


def test_supplement_fills_only_rows_it_answers(monkeypatch):
    base = [{"id": "a.png", "page": "p", "status": "kept", "kind": ng.KINDS[0], "ok": "Ya", "gold": "", "draft": "ꦏ", "note": ""},
            {"id": "b.png", "page": "p", "status": "no_match", "kind": ng.KINDS[0], "ok": "Tidak ada draf", "gold": "", "draft": "", "note": "kosong"},
            {"id": "c.png", "page": "p", "status": "no_match", "kind": ng.KINDS[0], "ok": "Tidak ada draf", "gold": "", "draft": "", "note": ""},
            {"id": "d.png", "page": "p", "status": "no_match", "kind": ng.KINDS[0], "ok": "Tidak ada draf", "gold": "", "draft": "", "note": ""}]
    extra = [{"id": "b.png", "page": "p", "status": "no_match", "kind": ng.KINDS[0], "ok": "Tidak ada draf", "gold": "ꦒꦏ", "draft": "", "note": "diisi"},
             {"id": "c.png", "page": "p", "status": "no_match", "kind": ng.KINDS[3], "ok": "", "gold": "", "draft": "", "note": ""},
             {"id": "d.png", "page": "p", "status": "no_match", "kind": ng.KINDS[0], "ok": "Tidak ada draf", "gold": "", "draft": "", "note": ""},
             {"id": "a.png", "page": "p", "status": "kept", "kind": ng.KINDS[0], "ok": "", "gold": "", "draft": "ꦏ", "note": ""},
             {"id": "x.png", "page": "p", "status": "kept", "kind": ng.KINDS[0], "ok": "Ya", "gold": "ꦏ", "draft": "ꦏ", "note": ""}]
    books = {"utama.xlsx": {"rows": base, "checker": {"name": "A"}}, "susulan.xlsx": {"rows": extra, "checker": {"name": "B"}}}
    monkeypatch.setattr(ng, "read_workbook", lambda path: books[path.name])
    rows, checker = ng.merged_rows(["utama.xlsx", "susulan.xlsx"])
    got = {r["id"]: r for r in rows}
    assert checker == {"name": "A"} and list(got) == ["a.png", "b.png", "c.png", "d.png"]      # baris asing di susulan diabaikan
    assert (got["b.png"]["gold"], got["b.png"]["note"], got["b.png"]["status"]) == ("ꦒꦏ", "diisi", "no_match")
    assert got["c.png"]["kind"] == ng.KINDS[3] and ng.final_label(got["c.png"]) is None      # dinyatakan tidak terbaca
    assert got["d.png"] == base[3] and got["a.png"] == base[0]                                 # tanpa jawaban baru: tidak berubah
    assert ng.merged_rows(["utama.xlsx"])[0] == base
