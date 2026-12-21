"""Versi MLWA (scripts/paper_mlwa.py): sitasi APA penulis-tahun, versi blind tanpa jejak identitas.

Hanya membangkitkan teks LaTeX (tanpa Tectonic), jadi cepat dan tidak butuh TeX.
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
paper_mlwa = pytest.importorskip("paper_mlwa")
apa_bib = pytest.importorskip("apa_bib")


@pytest.fixture(scope="module")
def texts():
    return {blind: paper_mlwa.manuscript(blind) for blind in (False, True)}


def test_no_numeric_cites(texts):
    for tex in texts.values():
        assert r"\cite{" not in tex
        assert r"\usepackage[authoryear,round]{natbib}" in tex
        assert r"\bibliographystyle" not in tex


def test_every_cite_has_entry(texts):
    entries = apa_bib.parse()
    for tex in texts.values():
        keys = set()
        for m in re.finditer(r"\\cite(?:p|t|year)\{([^}]+)\}", tex):
            keys |= set(m.group(1).split(","))
        assert keys and keys <= set(entries)
        for k in keys:
            assert rf"]{{{k}}}" in tex, k  # \bibitem[...]{k}


def test_blind_has_no_identity(texts):
    blind = texts[True]
    assert paper_mlwa.leaks(blind) == []
    assert r"\printcredits" not in blind
    assert r"\section*{Funding}" not in blind and r"\section*{Acknowledgments}" not in blind
    assert "Anonymous" in blind


def test_nonblind_has_all_five_authors(texts):
    nb = texts[False]
    for name, mail, _ in paper_mlwa.AUTHORS:
        assert name in nb and mail in nb
    assert "Wawan Firgiawan" in nb
    for sec in ("Declaration of competing interest", "Data availability", "Funding", "Acknowledgments"):
        assert rf"\section*{{{sec}" in nb


def test_review_requests(texts):
    for tex in texts.values():
        body = tex.replace(paper_mlwa.FUNDING, "")  # kalimat dana baku Elsevier ("This research did not receive ...")
        assert "this research" not in body.lower()
        assert "reviewer's request" not in tex.lower()
        assert "A research gap remains." not in tex


def test_cover_letter_and_highlights_have_no_author_names_except_letter():
    letter = paper_mlwa.cover_letter()
    assert "Dwi Sunaryono" in letter and paper_mlwa.JOURNAL in letter
    hl = paper_mlwa.highlights_tex(True)
    assert paper_mlwa.leaks(hl) == []
