"""Versi templat Elsevier CAS (docs/paper_cas) dibangkitkan dari docs/paper_v4/main.tex dan tidak boleh tertinggal."""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import paper_cas as pc  # noqa: E402

SOURCE = pc.SOURCE.read_text(encoding="utf-8")


def test_committed_cas_paper_is_the_conversion_of_the_current_v4_paper():
    target = pc.TARGET / "main.tex"
    if not target.exists():
        pytest.skip("docs/paper_cas belum dibangkitkan")
    assert target.read_text(encoding="utf-8") == pc.convert(SOURCE), "jalankan ulang: python scripts/paper_cas.py"
    for name in ("cas-dc.cls", "cas-common.sty", "thumbnails/cas-email.jpeg", "fig1_signs.png", "fig5_errors.png"):
        assert (pc.TARGET / name).exists(), name


def test_conversion_changes_the_shell_and_keeps_the_content():
    out = pc.convert(SOURCE)
    assert out.count(r"\documentclass[a4paper,fleqn]{cas-dc}") == 1 and r"\maketitle" in out
    keys = re.findall(r"\\bibitem\{([^}]+)\}", SOURCE)
    assert re.findall(r"\\bibitem\{([^}]+)\}", out) == keys and len(keys) == 52
    for command in (r"\section{", r"\subsection{", r"\subsubsection{", r"\caption{", r"\begin{equation}", r"\cite{", r"\label{"):
        assert out.count(command) == SOURCE.count(command), command
    assert out.count(r"\section*{") == SOURCE.count(r"\unnumberedsection{") - 1 == 3   # judul References dibuat thebibliography
    assert "so the two figures are expected to bracket it." in out                    # kalimat user, tidak diubah
    abstract = pc.ascii_tex(pc.front_matter(SOURCE)["abstract"]).replace("%", r"\%").replace(r"\\%", r"\%")
    assert abstract in out and len(pc.front_matter(SOURCE)["abstract"].split()) <= 250


def test_layout_commands_of_the_old_template_are_gone_and_floats_use_cas_options():
    out = pc.convert(SOURCE)
    for old in (r"\looseness", "[!t]", "accessblue", r"\unnumberedsection", "titlesec", "fancyhdr", "fontspec", "label=\\arabic"):
        assert old not in out, old
    floats = len(re.findall(r"\\begin\{(?:table|figure)\*?\}", SOURCE))
    assert out.count("[pos=!t]") == floats == 15
    assert out.count("Y{") - 1 == SOURCE.count("C{") - 1 and not re.search(r"(?<![A-Za-z])C\{\d", out)   # -1: definisi kolom
    assert all(ord(c) < 128 for c in out)
    assert out.count(r"\begin{enumerate}[1)]") == 5


def test_highlights_follow_the_elsevier_limits_and_repeat_figures_of_the_abstract():
    assert 3 <= len(pc.HIGHLIGHTS) <= 5 and all(len(h) <= 85 for h in pc.HIGHLIGHTS)
    abstract = pc.front_matter(SOURCE)["abstract"].replace("\\%", "%")
    for figure in ("12.34%", "20.31%", "8%", "745", "1,199", "2.97"):
        assert figure in abstract and any(figure in h for h in pc.HIGHLIGHTS), figure
    assert not any(";" in h or "first" in h.lower() for h in pc.HIGHLIGHTS)


def test_single_column_variant_only_swaps_the_class():
    double, single = pc.convert(SOURCE), pc.convert(SOURCE, "single")
    assert single.replace("cas-sc", "cas-dc") == double
