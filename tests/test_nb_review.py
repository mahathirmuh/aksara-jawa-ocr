"""Fase 15: penyetaraan konvensi dan kategori suntingan di notebooks/nb_review.py."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.insert(0, str(ROOT))

from rapidfuzz.distance import Levenshtein  # noqa: E402

import nb_review as nr  # noqa: E402


def test_equivalences_are_cumulative_and_keep_letters_only():
    assert nr.normalize("Sa-yé, kèn 1", 0) == "sayékèn"
    assert nr.normalize("éèêe", 1) == "eeee"
    assert nr.normalize("éè", 0) == "éè"
    assert nr.normalize("anna ttu", 1) == "annattu"
    assert nr.normalize("anna ttu", 2) == "anatu"
    assert nr.normalize("dhatha", 2) == "dhatha"
    assert nr.normalize("dhatha", 3) == "data"


def test_doubled_letters_merge_before_digraphs_are_rewritten():
    assert nr.normalize("addha", 3) == "ada"


def test_keep_all_scores_digits_comma_and_full_stop_only():
    assert nr.keep_all("A-1, (b). ê") == "a1,b.ê"


def categories(hyp: str, ref: str) -> list[str]:
    return [nr.op_category(op, hyp, ref) for op in Levenshtein.editops(hyp, ref)]


def test_edit_categories():
    assert categories("kéna", "kêna") == ["e_family"]
    assert categories("haku", "aku") == ["letter_h"]
    assert categories("dhara", "dara") == ["dh_th"]
    assert categories("anna", "ana") == ["doubled_letter"]
    assert categories("mata", "maka") == ["other_substitution"]
    assert categories("kala", "kola") == ["a_o"]
