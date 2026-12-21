"""Fase 19: transkripsi buta ganda di notebooks/nb_blind.py (sampel, lembar tanpa draf, adjudikasi, CER berbobot lapis)."""

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.insert(0, str(ROOT / "scripts"))

import fase19 as f19  # noqa: E402
import nb_blind as nbl  # noqa: E402

KA, GA, NA_ = "ꦏ", "ꦒ", "ꦤ"
LINE, CUT, NOT_TEXT, UNREADABLE = nbl.KINDS


def answer(kind=LINE, text=KA * 10, image="i_p01_c0_l000.png", ident="T001"):
    return {"id": ident, "image": image, "kind": kind, "reason": "", "text": text, "note": ""}


def test_sample_skips_crops_a_reader_has_seen_and_draws_both_strata():
    items = nbl.sample()
    assert len(items) == 90 and len({i["image"] for i in items}) == 90
    assert sum(i["stratum"] == "kept" for i in items) == 30 and sum(i["stratum"] == "rejected" for i in items) == 60
    assert not {i["image"] for i in items} & nbl.seen_before() and len(nbl.seen_before()) == 132 + 210 - 11
    assert items == nbl.sample() and [i["image"] for i in items] != [i["image"] for i in nbl.sample(seed=4)]
    ids = [i["id"] for i in items]
    assert ids == sorted(ids) and [i["stratum"] for i in items[:30]] != ["kept"] * 30   # nomor ID tidak membawa lapis
    assert all((i["status"] == "kept") == (i["stratum"] == "kept") for i in items)


def test_the_two_readers_get_the_same_crops_in_different_orders():
    items = nbl.sample()
    a, b = nbl.order_for(items, "A"), nbl.order_for(items, "B")
    assert sorted(i["id"] for i in a) == sorted(i["id"] for i in b) == [i["id"] for i in items]
    assert [i["id"] for i in a] != [i["id"] for i in b] and a == nbl.order_for(items, "A")


def test_reader_workbook_holds_no_draft_label_or_filter_status(tmp_path):
    from openpyxl import load_workbook

    items = nbl.sample()[:6]
    assert any(i["draft"] for i in items)
    nbl.write_reader_book(tmp_path / "a.xlsx", items, "A")
    wb = load_workbook(tmp_path / "a.xlsx")
    cells = [str(c) for ws in wb.worksheets for row in ws.iter_rows(values_only=True) for c in row if c is not None]
    statuses = {"kept", "no_match", "free_boundary", "non_javanese", "aligner_cer", "tall", "rejected"}
    assert not statuses & set(cells)
    assert not any(0xA980 <= ord(ch) <= 0xA9DF for cell in cells for ch in cell)       # tidak ada teks aksara: tanpa draf
    assert wb[nbl.SHEET_MAP].sheet_state == "hidden" and len(wb[nbl.SHEET_LINES]._images) == 6
    read = nbl.read_reader_book(tmp_path / "a.xlsx")
    assert set(read["rows"]) == {i["id"] for i in items} and all(r["kind"] == "" and r["text"] == "" for r in read["rows"].values())


def test_differ_sends_only_real_disagreements_to_adjudication():
    assert not nbl.differ(answer(), answer())
    assert not nbl.differ(answer(kind=LINE), answer(kind=CUT))                 # dua jenis baris teks dengan teks sama
    assert nbl.differ(answer(), answer(text=KA * 9 + GA))
    assert nbl.differ(answer(), answer(kind=NOT_TEXT, text=""))
    assert nbl.differ(answer(kind=NOT_TEXT, text=""), answer(kind=UNREADABLE, text=""))
    assert not nbl.differ(answer(kind=NOT_TEXT, text=""), answer(kind=NOT_TEXT, text=""))
    assert nbl.differ(answer(kind="", text=""), answer(kind="", text=""))      # belum diisi: tidak boleh lolos diam-diam
    assert nbl.differ(answer(kind=LINE, text=""), answer(kind=LINE, text=KA))


def test_final_label_follows_agreement_first_and_the_adjudicator_otherwise():
    same = nbl.final_label(answer(), answer(), None)
    assert same == {"kind": "line", "text": KA * 10, "source": "both readers"}
    x, y = answer(), answer(text=GA * 10)
    assert nbl.final_label(x, y, None)["kind"] == "unresolved"
    assert nbl.final_label(x, y, {"verdict": "B", "text": ""})["text"] == GA * 10
    assert nbl.final_label(x, y, {"verdict": "A", "text": NA_})["text"] == KA * 10
    other = nbl.final_label(x, y, {"verdict": "Label lain", "text": NA_ * 3})
    assert other["text"] == NA_ * 3 and other["source"] == "adjudication (new label)"
    assert nbl.final_label(x, y, {"verdict": "Label lain", "text": ""})["kind"] == "unresolved"
    assert nbl.final_label(x, y, {"verdict": "Tidak terbaca", "text": ""})["kind"] == "not text"
    none = nbl.final_label(answer(kind=NOT_TEXT, text=""), answer(kind=NOT_TEXT, text=""), None)
    assert none["kind"] == "not text" and none["why"] == NOT_TEXT
    picked = nbl.final_label(x, answer(kind=NOT_TEXT, text=""), {"verdict": "B", "text": ""})
    assert picked["kind"] == "not text" and picked["source"] == "adjudication (reader B)"


def test_reader_agreement_reports_kappa_reader_cer_and_the_adjudication_list():
    a = {"1": answer(ident="1"), "2": answer(ident="2", text=KA * 10), "3": answer(ident="3", kind=NOT_TEXT, text=""), "4": answer(ident="4")}
    b = {"1": answer(ident="1"), "2": answer(ident="2", text=KA * 8 + GA * 2), "3": answer(ident="3", kind=NOT_TEXT, text=""),
         "4": answer(ident="4", kind=UNREADABLE, text="")}
    g = nbl.reader_agreement(a, b)
    assert g["crops"] == 4 and g["kind"]["agree"] == 3 and g["lines_transcribed_by_both"] == 2 and g["identical_transcriptions"] == 1
    assert g["reader_cer"] == pytest.approx(2 / 20) and g["to_adjudicate"] == ["2", "4"]


def blind_fixture():
    """4 baris kept (bobot 100 / 4) dan 2 baris ditolak (bobot 50 / 2) di dua halaman dua terbitan."""
    items, a, b, adj = [], {}, {}, {}
    models = [f19.OFFICIAL] + [f"{arm}_s{s}" for arm in ("ft", "ftctrl") for s in f19.SEEDS]
    reads = {m: {} for m in models}
    for n in range(7):
        ident, image, layer = f"T{n:03d}", f"i{n % 2}_p{n % 2:02d}_c0_l{n:03d}.png", "kept" if n < 4 else "rejected"
        truth = KA * 10
        items.append({"id": ident, "image": image, "page": f"i{n % 2}_p{n % 2:02d}", "status": layer, "stratum": layer,
                      "draft": truth if n != 1 else KA * 9 + GA})
        a[ident] = answer(text=truth, image=image, ident=ident)
        b[ident] = answer(text=truth if n != 2 else GA * 10, image=image, ident=ident)
        for m in models:
            wrong = (1 if layer == "kept" else 2) if m.startswith("ft_") else (2 if layer == "kept" else 6)
            reads[m][image] = GA * wrong + KA * (10 - wrong)
    adj["T002"] = {"verdict": "A", "text": "", "reason": "x"}
    a["T006"], b["T006"] = answer(kind=NOT_TEXT, text="", ident="T006"), answer(kind=NOT_TEXT, text="", ident="T006")
    return items, a, b, adj, reads


def test_analysis_weights_each_stratum_to_its_population_size():
    items, a, b, adj, reads = blind_fixture()
    out = nbl.analyze(items, a, b, adj, reads, sizes={"kept": 100, "rejected": 60}, resamples=300)
    assert out["kinds"] == {"line": 6, "not text": 1} and out["gold_lines"] == 6 and out["drawn"] == {"kept": 4, "rejected": 3}
    assert out["label_source"] == {"both readers": 5, "adjudication (reader A)": 1}
    # kept: 4 baris x bobot 25; ditolak: 2 baris berlabel x bobot 20 (60 / 3 ditarik)
    official = (25 * 4 * 2 + 20 * 2 * 6) / (25 * 4 * 10 + 20 * 2 * 10)
    assert out["cer"]["weighted, all strata"][f19.OFFICIAL] == pytest.approx(official)
    assert out["cer"]["kept"][f19.OFFICIAL] == pytest.approx(0.2) and out["cer"]["rejected"]["ft"] == pytest.approx([0.2] * 3)
    e = out["effects"]["ft - ftctrl (weighted, all strata)"]
    assert e["mean_diff"] == pytest.approx((25 * 4 * 1 + 20 * 2 * 2) / 1400 - official) and e["established"]
    assert e["ci95_pages"][1] < 0 and e["ci95_issues"][1] < 0 and e["ci95_hier"][1] < 0 and e["pages"] == 2
    q = out["aligner_label"]["kept"]
    assert q["lines"] == 4 and q["exact"] == pytest.approx(0.75) and q["cer"] == pytest.approx(1 / 40)


def test_full_round_trip_through_the_three_workbooks(tmp_path):
    from openpyxl import load_workbook

    items = nbl.sample()[:8]
    paths = {}
    for reader in nbl.READERS:
        paths[reader] = tmp_path / f"{reader}.xlsx"
        nbl.write_reader_book(paths[reader], nbl.order_for(items, reader), reader)
        wb = load_workbook(paths[reader])
        ws = wb[nbl.SHEET_LINES]
        for row in ws.iter_rows(min_row=2, max_col=nbl.B_ID):
            ident = row[nbl.B_ID - 1].value
            n = int(ident[1:])
            if n == 1:
                row[nbl.B_KIND - 1].value, row[nbl.B_REASON - 1].value = nbl.KINDS[2], "huruf Latin"
            else:
                row[nbl.B_KIND - 1].value = nbl.KINDS[0]
                row[nbl.B_TEXT - 1].value = (GA if (n == 2 and reader == "B") else KA) * 12 + " "
        wb.save(paths[reader])
    out = nbl.compare(str(paths["A"]), str(paths["B"]), tmp_path / "adj.xlsx")
    assert out["agreement"]["to_adjudicate"] == ["T002"] and out["agreement"]["identical_transcriptions"] == 6
    wb = load_workbook(tmp_path / "adj.xlsx")
    ws = wb[nbl.SHEET_LINES]
    assert ws.max_row == 2 and ws.cell(2, nbl.A_TEXT_A).value == KA * 12 and ws.cell(2, nbl.A_TEXT_B).value == GA * 12
    ws.cell(2, nbl.A_VERDICT).value, ws.cell(2, nbl.A_REASON).value = "B", "citra menunjukkan ga"
    wb.save(tmp_path / "adj.xlsx")
    verdicts = nbl.read_adjudication(tmp_path / "adj.xlsx")["rows"]
    assert verdicts == {"T002": {"verdict": "B", "text": "", "reason": "citra menunjukkan ga"}}
    a, b = nbl.read_reader_book(paths["A"])["rows"], nbl.read_reader_book(paths["B"])["rows"]
    final = {i["id"]: nbl.final_label(a[i["id"]], b[i["id"]], verdicts.get(i["id"])) for i in items}
    assert final["T001"]["kind"] == "not text" and final["T002"]["text"] == GA * 12 and final["T003"]["text"] == KA * 12


def test_draft_preview_scores_drafted_crops_only_and_names_its_labels(tmp_path):
    """Analisis sementara: label = draf penyelaras. Potongan tanpa draf tidak dinilai, dan keluarannya tidak menyebut pembaca."""
    items, _, _, _, reads = blind_fixture()
    items[5] = dict(items[5], draft="")                      # satu potongan ditolak tanpa draf (tanpa jangkar)
    target = tmp_path / "draft.json"
    out = nbl.draft_preview(items, reads, sizes={"kept": 100, "rejected": 60}, resamples=300, target=target)
    assert out["lines"] == 6 and out["without_draft"] == 1 and out["scored_by_stratum"] == {"kept": 4, "rejected": 2}
    assert "NOT reader transcriptions" in out["labels"] and not {"label_source", "aligner_label", "kinds", "readers"} & set(out)
    # baris kept ke-2 berdraf salah satu karakter: draf itulah labelnya di sini (bukan label pembaca)
    kept = out["cer"]["kept"]
    assert kept["lines"] == 4 and kept[f19.OFFICIAL] == pytest.approx((2 + 3 + 2 + 2) / 40)
    e = out["effects"]["ft - ftctrl (weighted, all strata)"]
    assert e["lines"] == 6 and e["mean_diff"] < 0 and e["established"]
    text = target.with_suffix(".md").read_text(encoding="utf-8")
    assert "BUKAN hasil transkripsi buta" in text and json.loads(target.read_text(encoding="utf-8"))["lines"] == 6
    assert nbl.draft_answers(items)[items[5]["id"]]["kind"] == ""


def test_draft_preview_does_not_touch_the_blind_sample_or_its_summary():
    """Sampel seed 3 tetap sama, dan analisis sementara tidak menulis ke berkas hasil transkripsi buta."""
    assert nbl.DRAFT.parent.name == "rep_seeds" and nbl.DRAFT.name == "summary_fase19_draft.json"
    items = nbl.sample()
    assert len(items) == 90 and Counter(i["stratum"] for i in items) == {"kept": 30, "rejected": 60}
    assert sum(bool(i["draft"]) for i in items) == 75
