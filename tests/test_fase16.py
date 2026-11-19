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
