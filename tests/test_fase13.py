"""Test fase 13: analisis urutan logis, bootstrap hierarkis, dan sensitivitas penyelaras Kajawen."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "scripts"))

import eval_kajawen as ek  # noqa: E402
import rep_seeds as rs  # noqa: E402
import synth_single_line as ssl  # noqa: E402
from src.tokenizer import Tokenizer  # noqa: E402

LINE = "ꦏꦺꦴꦠ ꦱꦺꦤꦶ"


def rows(cer_by_page: dict[str, float], length: int = 100) -> list[dict]:
    """Satu baris per halaman dengan CER yang diminta (edit = CER x panjang referensi)."""
    return [{"page": p, "ref": "x" * length, "edits": round(c * length)} for p, c in cer_by_page.items()]


def test_hier_ci_lets_the_seed_spread_into_the_interval():
    pages = [f"p{i}" for i in range(6)]
    base = {s: rows({p: 0.2 for p in pages}) for s in (1, 2, 3)}
    shifted = {1: 0.1, 2: 0.1, 3: -0.3}  # dua seed +0,1, satu seed -0,3; tiap halaman sama
    arm = {s: rows({p: 0.2 + d for p in pages}) for s, d in shifted.items()}
    paired = rs.paired(arm, base, (1, 2, 3), resamples=2000)
    assert paired["ci95_pages"][0] == pytest.approx(paired["ci95_pages"][1])  # halaman seragam: selang page saja nol lebarnya
    lo, hi = rs.hier_ci(arm, base, (1, 2, 3), resamples=2000)
    assert lo == pytest.approx(-0.3) and hi == pytest.approx(0.1)  # 1/27 kemungkinan ketiga undian = seed 3
    same = rs.hier_ci(base, base, (1, 2, 3), resamples=200)
    assert same == (0.0, 0.0)


def test_mark_stats_counts_recall_and_precision_of_pre_base_signs():
    good = rs.mark_stats([{"ref": LINE, "hyp": LINE}])
    assert good["taling"] == {"n": 2, "hits": 2, "emitted": 2, "recall": 1.0, "precision": 1.0}
    assert good["tarung"]["n"] == 1 and good["dirga mure"]["n"] == 0 and good["dirga mure"]["recall"] is None
    lost = rs.mark_stats([{"ref": LINE, "hyp": LINE.replace("ꦺ", "", 1)}])
    assert lost["taling"]["hits"] == 1 and lost["taling"]["precision"] == 1.0
    spaced = rs.mark_stats([{"ref": LINE.replace(" ", ""), "hyp": LINE}], no_space=True)
    assert spaced["taling"]["recall"] == 1.0


def test_kajawen_sensitivity_reuses_readings_and_scores_kept_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(ek, "OUT", tmp_path)
    (tmp_path / "pred").mkdir()
    (tmp_path / "pred" / "run.jsonl").write_text('{"image": "images/a.png", "hyp": "ꦏ ꦱ"}\n', encoding="utf-8")
    have = ek.readings("run")
    assert have == {"images/a.png": "ꦏ ꦱ"}
    label_rows = [{"image_path": "images/a.png", "text": "ꦏꦱ", "source_id": "p1", "status": "kept"},
                  {"image_path": "images/b.png", "text": "ꦤ", "source_id": "p1", "status": "aligner_cer"}]
    assert ek.read_missing("run", label_rows[:1], tmp_path, have) == 0  # semua potongan sudah dibaca: tidak membaca lagi
    scored = ek.scored(label_rows, {**have, "images/b.png": "ꦤ"})
    assert [r["key"] for r in scored] == [("images/a.png", "ꦏꦱ")]  # hanya status kept
    assert scored[0]["edits"] == 0  # spasi keluaran dibuang, seperti metrik utama Kajawen


def test_kajawen_alternative_aligners_are_never_evaluated():
    assert {"align_s4", "align_noscan_s4", "align_nofonts_s4"} <= ek.NOT_EVALUATED
    assert set(rs.ALIGNERS) == {"align_noscan_s4", "align_nofonts_s4"}
    assert {rs.ALIGNERS[a] for a in rs.ALIGNERS} <= set(rs.ARMS)


def test_logical_runs_use_the_full_recipe_plus_logical_order():
    assert rs.LOGICAL == ["--logical-order"]
    assert "--logical-order" not in rs.FULL and "--logical-order" not in rs.BASE


def test_kajawen_page_check_helpers():
    import kajawen_checks as kc

    assert kc.issue_of("kajawen_1927-02-10_p16") == kc.issue_of("1927-02-10_p16") == "1927-02-10"
    # hanya huruf dan tanda aksara Jawa: spasi, huruf Latin, angka Arab, dan angka Jawa dibuang
    assert kc.keep("ꦏꦭꦶ ꦲꦤ꧀ x 12 ꧑꧒") == "ꦏꦭꦶꦲꦤ꧀"
    pages = [{"page": p, "issue": p[:1], "ref": "x" * 10, "edits": e} for p, e in (("a1", 1), ("a2", 1), ("b1", 3))]
    lo, hi = kc.cluster_ci(pages, "issue", resamples=500)
    assert 0.1 <= lo <= hi <= 0.3
    same = {s: pages for s in (1, 2, 3)}
    worse = {s: [dict(r, edits=r["edits"] + 1) for r in pages] for s in (1, 2, 3)}
    e = kc.paired_clusters(worse, same, "issue", resamples=200)
    assert e["mean_diff"] == pytest.approx(0.1) and e["established"] and e["clusters"] == 2


def test_synthetic_references_do_not_depend_on_the_checkpoint_tokenizer():
    tok = Tokenizer.load(ROOT / "data" / "tokenizer.json")
    y = torch.tensor(tok.encode(tok.to_visual(LINE)))
    assert ssl.references([(None, y)], tok) == [LINE]
