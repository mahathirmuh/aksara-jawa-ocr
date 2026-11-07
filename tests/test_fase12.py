"""Fase 12: selisih berpasangan antar-seed (rep_seeds.paired) dan pembacaan prediksi tanpa spasi (set Kajawen)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "scripts"))

import rep_seeds as R  # noqa: E402


def rows(edits_per_page: dict[str, list[int]], ref_len: int = 10) -> list[dict]:
    return [{"page": p, "ref": "x" * ref_len, "edits": e, "norm": ref_len} for p, es in edits_per_page.items() for e in es]


def test_paired_diffs_match_direct_cer_and_rule():
    pages = {f"p{i}": [1, 2] for i in range(8)}
    worse = {f"p{i}": [2, 3] for i in range(8)}                     # +1 suntingan per baris di semua halaman
    a = {s: rows(worse) for s in (1, 2, 3)}
    b = {s: rows(pages) for s in (1, 2, 3)}
    f = R.paired(a, b, (1, 2, 3), resamples=500)
    assert [round(x, 6) for x in f["diff_per_seed"]] == [0.1, 0.1, 0.1]
    assert f["ci95_pages"][0] <= 0.1 <= f["ci95_pages"][1]
    assert f["established"] and f["pages"] == 8


def test_paired_needs_same_sign_across_seeds():
    base = {f"p{i}": [2, 2] for i in range(8)}
    up = {f"p{i}": [4, 4] for i in range(8)}
    down = {f"p{i}": [1, 1] for i in range(8)}
    a = {1: rows(up), 2: rows(up), 3: rows(down)}
    b = {s: rows(base) for s in (1, 2, 3)}
    f = R.paired(a, b, (1, 2, 3), resamples=500)
    assert f["mean_diff"] > 0 and not f["established"]           # rata-rata positif, tetapi tanda berbeda antar-seed


def test_load_pred_no_space_strips_hypothesis_only(tmp_path):
    (tmp_path / "m.jsonl").write_text(json.dumps({"page": "p", "ref": "ꦏꦮ", "hyp": "ꦏ ꦮ"}, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    literal = R.load_pred("m", tmp_path)
    spaceless = R.load_pred("m", tmp_path, no_space=True)
    assert literal[0]["edits"] == 1 and spaceless[0]["edits"] == 0
    assert R.cer(spaceless) == 0 and R.ned(literal) == 1 / 3
