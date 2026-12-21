"""Rilis bacaan mentah (scripts/release_predictions.py): bacaan Kajawen sebagai teks, NusaAksara hanya angka."""

import csv
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "scripts"))

import release_predictions as rp  # noqa: E402

KA, GA = "ꦏ", "ꦒ"
JAVANESE = re.compile(r"[ꦀ-꧟]")


def dump(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_write_set_orders_crops_and_keeps_partial_models(tmp_path, monkeypatch):
    lines = tmp_path / "lines.jsonl"
    dump(lines, [{"page": "p1", "col": 1, "idx": 0, "image": "p1/c.png"}, {"page": "p1", "col": 0, "idx": 1, "image": "p1/b.png"},
                 {"page": "p1", "col": 0, "idx": 0, "image": "p1/a.png"}])
    labelled, extra = tmp_path / "pred", tmp_path / "extra"
    dump(labelled / "full.jsonl", [{"image": "images/a.png", "hyp": KA + " " + GA}, {"image": "images/c.png", "hyp": GA}])
    dump(extra / "full.jsonl", [{"image": "images/b.png", "hyp": ""}])
    dump(labelled / "part.jsonl", [{"image": "images/c.png", "hyp": KA}])
    monkeypatch.setitem(rp.SETS, "dev", (labelled, extra, lines, tmp_path / "labels.tsv"))
    assert rp.write_set("dev", tmp_path / "out") == {"full": 3, "part": 1}
    text = (tmp_path / "out" / "dev" / "full.tsv").read_text(encoding="utf-8")
    assert text == f"image\tprediction\na.png\t{KA} {GA}\nb.png\t\nc.png\t{GA}\n"
    assert (tmp_path / "out" / "dev" / "part.tsv").read_text(encoding="utf-8") == f"image\tprediction\nc.png\t{KA}\n"

    (tmp_path / "labels.tsv").write_text(f"image_path\ttext\tsource_id\nimages/a.png\t{KA}{KA}\tp1\nimages/c.png\t{GA}\tp1\n", encoding="utf-8")
    assert rp.kajawen_cer("dev", "full", tmp_path / "out") == pytest.approx(1 / 3)  # spasi bacaan dibuang, ga lawan ka


def test_prediction_with_a_tab_stops_the_release(tmp_path, monkeypatch):
    lines = tmp_path / "lines.jsonl"
    dump(lines, [{"page": "p1", "col": 0, "idx": 0, "image": "p1/a.png"}])
    dump(tmp_path / "pred" / "m.jsonl", [{"image": "images/a.png", "hyp": KA + "\t" + GA}])
    monkeypatch.setitem(rp.SETS, "dev", (tmp_path / "pred", tmp_path / "extra", lines, tmp_path / "labels.tsv"))
    with pytest.raises(SystemExit):
        rp.write_set("dev", tmp_path / "out")


def test_scores_carry_numbers_only(tmp_path):
    dump(tmp_path / "pred" / "m.jsonl", [{"image": "images/Jawa_0_0.png", "page": "nusaaksara_hal_0", "kind": "cetak", "ref": KA + GA + KA, "hyp": KA + " " + KA},
                                         {"image": "images/Jawa_1_0.png", "page": "nusaaksara_hal_1", "kind": "tulisan tangan", "ref": KA + " " + GA, "hyp": KA + GA}])
    target = tmp_path / "scores.tsv"
    assert rp.write_scores(target, tmp_path / "pred") == 2
    text = target.read_text(encoding="utf-8")
    assert not JAVANESE.search(text)
    with target.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert list(rows[0]) == rp.SCORE_COLUMNS
    assert [rows[0][k] for k in rp.SCORE_COLUMNS] == ["m", "Jawa_0_0.png", "nusaaksara_hal_0", "cetak", "3", "3", "1", "3", "1"]
    assert [rows[1][k] for k in ("ref_len", "edits", "ref_len_no_space", "edits_no_space")] == ["3", "1", "2", "0"]
    assert rp.nusa_cer("m", "cetak", target) == pytest.approx(1 / 3) and rp.nusa_cer("m", None, target) == pytest.approx(2 / 6)


def test_released_nusaaksara_scores_hold_no_script_text():
    """Berkas yang ikut repo: teks label dan teks bacaan NusaAksara tidak boleh ada di dalamnya."""
    if not rp.SCORES.exists():
        pytest.skip("berkas skor belum dibuat")
    text = rp.SCORES.read_text(encoding="utf-8")
    assert not JAVANESE.search(text)
    assert text.splitlines()[0].split("\t") == rp.SCORE_COLUMNS


def test_released_files_reproduce_the_paper_figures():
    if not (rp.PRED / "fresh" / "fase9_ctrl.tsv").exists() or not rp.SCORES.exists():
        pytest.skip("berkas rilis belum dibuat")
    rp.check()


def test_complete_fresh_copies_unlabelled_crops_and_normalises_paths(tmp_path):
    release, crops = tmp_path / "fresh", tmp_path / "lines"
    (release / "images").mkdir(parents=True)
    (crops / "p1").mkdir(parents=True)
    (release / "images" / "a.png").write_bytes(b"lama")
    (crops / "p1" / "a.png").write_bytes(b"lain")
    (crops / "p1" / "b.png").write_bytes(b"baru")
    dump(release / "lines.jsonl", [{"page": "p1", "image": "p1/a.png", "col": 0, "idx": 0, "label": KA}, {"page": "p1", "image": "p1/b.png", "col": 0, "idx": 1}])
    assert rp.complete_fresh(release, crops) == 1
    assert (release / "images" / "a.png").read_bytes() == b"lama" and (release / "images" / "b.png").read_bytes() == b"baru"
    rows = rp.jsonl(release / "lines.jsonl")
    assert [r["image"] for r in rows] == ["images/a.png", "images/b.png"] and rows[0]["label"] == KA
    assert rp.complete_fresh(release, crops) == 0  # dijalankan ulang tidak mengubah apa pun
