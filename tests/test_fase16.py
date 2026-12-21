"""Fase 16: Holm, nilai p permutasi, dan resep fine-tune."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "scripts"))

import fase16  # noqa: E402
import rep_seeds as rs  # noqa: E402


def test_holm_step_down_is_monotone_and_capped():
    adj = fase16.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert adj["a"] == 0.04 and adj["c"] == 0.09 and adj["b"] == 0.09 and adj["d"] == 0.5


def rows(page_edits, seeds=(1, 2, 3)):
    return {s: [{"page": p, "edits": e, "ref": "x" * 100} for p, e in page_edits.items()] for s in seeds}


def test_permutation_p_is_small_for_a_consistent_effect_and_large_for_none():
    pages = {f"p{i}": 20 for i in range(12)}
    better = {f"p{i}": 10 for i in range(12)}
    assert fase16.perm_p(rows(better), rows(pages), (1, 2, 3), permutations=2000) < 0.01
    assert fase16.perm_p(rows(pages), rows(pages), (1, 2, 3), permutations=2000) == 1.0


def test_finetune_args_keep_the_full_recipe_and_use_real_validation():
    for flag in ("--extra-fonts", "--augment", "--drop-space-prob", "--track-prob", "--standard-prob", "--font-fixes", "--train-lines"):
        assert flag in fase16.FT_ARGS
    assert fase16.FT_ARGS[fase16.FT_ARGS.index("--lr") + 1] == "2e-4"
    assert fase16.FT_ARGS[fase16.FT_ARGS.index("--steps") + 1] == "1000"
    assert "--real-val" in fase16.FT_ARGS and "--real-train" not in fase16.FT_ARGS
    assert fase16.FT_ARGS[fase16.FT_ARGS.index("--train-lines") + 1] == rs.FULL[rs.FULL.index("--train-lines") + 1]


def test_fresh_page_rows_join_all_crops_in_reading_order(tmp_path, monkeypatch):
    """Fase 18: CER halaman memakai SEMUA potongan (juga yang ditolak penyelaras), urut kolom lalu baris, tanpa spasi dan angka."""
    import json

    ka, ga, na = "ꦏ", "ꦒ", "ꦤ"
    fresh, pred, extra = tmp_path / "fresh", tmp_path / "pred", tmp_path / "extra"
    for d in (fresh, pred, extra):
        d.mkdir()
    crops = [("1927-01-01_p02", 1, 0, "c"), ("1927-01-01_p02", 0, 1, "b"), ("1927-01-01_p02", 0, 0, "a"), ("1928-02-02_p03", 0, 0, "d")]
    (fresh / "all_lines.jsonl").write_text("".join(json.dumps({"page": p, "image": f"{p}/{n}.png", "col": c, "idx": i, "status": "kept"}) + "\n"
                                                    for p, c, i, n in crops), encoding="utf-8")
    monkeypatch.setattr(fase16, "FRESH", fresh)
    monkeypatch.setattr(fase16, "FRESH_PRED", pred)
    monkeypatch.setattr(fase16, "FRESH_EXTRA", extra)
    assert [r["image"].split("/")[1] for r in fase16.fresh_crops()] == ["a.png", "b.png", "c.png", "d.png"]

    line = lambda name, hyp: json.dumps({"image": f"images/{name}.png", "hyp": hyp}) + "\n"  # noqa: E731
    (pred / "m.jsonl").write_text(line("a", ka + " " + ga) + line("d", na + "꧑"), encoding="utf-8")  # berlabel: jalur lain, nama sama
    (extra / "m.jsonl").write_text(line("b", "x" + na) + line("c", ka), encoding="utf-8")  # potongan yang ditolak penyelaras
    assert fase16.fresh_readings("m") == {"a.png": ka + " " + ga, "d.png": na + "꧑", "b.png": "x" + na, "c.png": ka}

    refs = {"1927-01-01_p02": ka + ga + na + ka, "1928-02-02_p03": ga, "1928-02-02_p09": ka * 3}
    got = {r["page"]: r for r in fase16.fresh_page_rows("m", refs)}
    assert (got["1927-01-01_p02"]["edits"], got["1927-01-01_p02"]["hyp_len"], got["1927-01-01_p02"]["issue"]) == (0, 4, "1927-01-01")
    assert (got["1928-02-02_p03"]["edits"], got["1928-02-02_p03"]["hyp_len"]) == (1, 1)  # angka Jawa dibuang, na lawan ga
    assert (got["1928-02-02_p09"]["edits"], got["1928-02-02_p09"]["hyp_len"]) == (3, 0)  # halaman tanpa potongan tetap dihitung


def test_page_models_are_the_seven_final_models():
    assert fase16.FINAL_MODELS == ["fase9_ctrl", "ft_s1", "ftctrl_s1", "ft_s2", "ftctrl_s2", "ft_s3", "ftctrl_s3"]
