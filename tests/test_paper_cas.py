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
    for name in ("cas-dc.cls", "cas-common.sty", "cas-model2-names.bst", "refs.bib", "thumbnails/cas-email.jpeg", "fig1_signs.png", "fig5_errors.png"):
        assert (pc.TARGET / name).exists(), name


def test_conversion_changes_the_shell_and_keeps_the_content():
    out = pc.convert(SOURCE)
    assert out.count(r"\documentclass[a4paper,fleqn]{cas-dc}") == 1 and r"\maketitle" in out
    keys = re.findall(r"\\bibitem\{([^}]+)\}", SOURCE)
    assert pc.bib_keys() == keys and len(keys) == 52                      # daftar pustaka kini lewat BibTeX
    assert r"\bibitem" not in out and out.count(r"\bibliographystyle{cas-model2-names}") == 1 and out.count(r"\bibliography{refs}") == 1
    assert set(re.findall(r"\\cite\{([^}]+)\}", out)) and {k for group in re.findall(r"\\cite\{([^}]+)\}", out) for k in group.split(",")} == set(keys)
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
    assert out.count(r"\begin{enumerate}[1)]") == 3   # kontribusi, data evaluasi, langkah sampel latih; kesimpulan dan arah riset berupa paragraf sejak 2026-12-21


def test_highlights_follow_the_elsevier_limits_and_repeat_figures_of_the_abstract():
    assert 3 <= len(pc.HIGHLIGHTS) <= 5 and all(len(h) <= 85 for h in pc.HIGHLIGHTS)
    abstract = pc.front_matter(SOURCE)["abstract"].replace("\\%", "%")
    figures = [n for h in pc.HIGHLIGHTS for n in re.findall(r"\d[\d.,]*\d%?|\d%?", h)]
    assert {"12.34%", "20.31%", "8%", "745", "8.59%", "1,199", "2.97"} <= set(figures)
    assert all(n in abstract for n in figures), [n for n in figures if n not in abstract]   # tidak ada angka di luar abstrak
    for phrase in ("segmentation-free", "visual order", "rule-based transliterator", "nine fonts", "no real image", "fine-tuning"):
        assert phrase in abstract, phrase                                                    # butir metode memang isi abstrak
    assert not any(";" in h or "first" in h.lower() or re.search(r"\bwith", h.lower()) for h in pc.HIGHLIGHTS)


def test_single_column_variant_only_swaps_the_class():
    double, single = pc.convert(SOURCE), pc.convert(SOURCE, "single")
    assert single.replace("cas-sc", "cas-dc") == double


def bib_entries() -> dict:
    text = pc.BIB.read_text(encoding="utf-8")
    out = {}
    for block in re.split(r"\n(?=@)", text):
        head = re.match(r"@(\w+)\{([^,\s]+),", block)
        if head:
            fields = {k: v for k, v in re.findall(r"^\s*(\w+)\s*=\s*\{(.*)\},?\s*$", block, flags=re.M)}
            out[head.group(2)] = (head.group(1), fields)
    return out


def plain(text: str) -> str:
    """Bentuk pembanding: tanpa kurung kurawal, perintah aksen, dan tanda baca; huruf kecil."""
    for char, command in pc.ACCENTS.items():
        text = text.replace(char, command)
    text = re.sub(r"\\[`'^\"]", "", text).replace("\\L", "L")            # huruf beraksen tetap satu kata
    text = re.sub(r"[{}]", "", text)
    text = re.sub(r"\\emph|\\url|\\&|\\_", " ", text)
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def test_every_bibtex_entry_repeats_its_reference_in_the_v4_paper():
    items = dict(re.findall(r"^\\bibitem\{([^}]+)\} (.*)$", SOURCE, flags=re.M))
    entries = bib_entries()
    assert list(entries) == list(items) and all(ord(c) < 128 for c in pc.BIB.read_text(encoding="utf-8"))
    for key, (kind, f) in entries.items():
        ref = plain(items[key])
        assert kind in {"article", "inproceedings", "book", "misc"}, key
        assert plain(f["title"]) in ref, (key, "title")
        for name in ("journal", "booktitle", "publisher", "address", "howpublished", "url", "doi", "note"):
            if name in f:
                assert plain(f[name]) in ref, (key, name)
        for name, mark in (("volume", "vol"), ("number", "no"), ("pages", "")):
            if name in f:
                assert f"{mark} {plain(f[name])} ".lstrip() in ref + " ", (key, name)
        if f["year"] != "n.d.":
            assert f["year"] in items[key], (key, "year")
        else:
            assert "Accessed on" in items[key] and not re.search(r"\b(19|20)\d\d\b", items[key].split("Accessed on")[0]), key
        if "author" in f:
            for person in f["author"].split(" and "):
                name = "et al" if person == "others" else " ".join(reversed([part.strip() for part in person.split(",", 1)]))
                assert f" {plain(name)} " in f" {ref} ", (key, person)             # inisial dan nama keluarga, urutan IEEE
            assert len(f["author"].split(" and ")) == len(re.split(r", and | and |, ", items[key].split(", ``")[0].split(", \\emph")[0].replace(" et al.", ", others"))), (key, "jumlah penulis")
        assert ("doi" in f) == ("doi: " in items[key]), (key, "doi")
