"""Paper dalam templat Elsevier CAS (cas-dc, dua kolom), dibangkitkan dari docs/paper_v4/main.tex.

  python scripts/paper_cas.py            # -> docs/paper_cas/main.tex (+ kelas CAS, gambar)
  python scripts/paper_cas.py --single   # satu kolom (cas-sc)
  XDG_CACHE_HOME=.tools/cache .tools/tectonic/tectonic --outdir docs/paper_cas docs/paper_cas/main.tex

Sumber isi tetap SATU: docs/paper_v4/main.tex. Skrip ini hanya mengganti kulitnya (kelas, bagian depan, format float, daftar
pustaka lewat BibTeX dari docs/paper_cas/refs.bib) dan tidak menyentuh kalimat, angka, atau tabel. Sesudah paper_v4 berubah, jalankan ulang skrip ini:
`tests/test_paper_cas.py` gagal bila docs/paper_cas/main.tex tertinggal.

Yang TIDAK dibuat skrip, karena harus datang dari penulis: pernyataan CRediT, pernyataan kepentingan, dan pernyataan
pemakaian AI. Sorotan (highlights) di bawah disusun dari abstrak dan boleh diganti penulis.
"""

import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "paper_v4" / "main.tex"
TARGET = ROOT / "docs" / "paper_cas"
TEMPLATE = ROOT / "els-cas-templates"          # bundel Elsevier CAS 2.4 (LPPL), ditaruh user di akar repo
CLASS_FILES = ("cas-dc.cls", "cas-sc.cls", "cas-common.sty", "cas-model2-names.bst")
THUMBNAILS = ("cas-email.jpeg", "cas-url.jpeg")   # ikon alamat surel di catatan kaki penulis
BIB = TARGET / "refs.bib"                         # ditulis tangan (BibTeX), BUKAN dibangkitkan: lihat bibliography()

TITLE = ("Visual-Order CRNN-CTC Recognition and Rule-Based Transliteration for Printed Javanese Script Lines "
         "Using Synthetic Training Data")
SHORT_TITLE = "CRNN-CTC recognition and transliteration of printed Javanese script lines"
AUTHORS = ("Dhayu Intan Nareswari", "Mahathir Muhammad", "Dwi Sunaryono", "Bilqis Amaliah", "Wawan Firgiawan")
AFFILIATION = ("Department of Informatics, Faculty of Intelligent Electrical and Informatics Technology, "
               "Institut Teknologi Sepuluh Nopember (ITS)")
CORRESPONDING = ("Dwi Sunaryono", "dwi.syn@its.ac.id")
# Sorotan: tiga sampai lima butir, masing-masing paling banyak 85 karakter (aturan Elsevier). Mengikuti abstrak:
# tiga butir metode yang diusulkan, lalu hasil utama dan satu pendukung. Semua angkanya ada di abstrak.
HIGHLIGHTS = (
    "A segmentation-free pipeline reads printed Javanese script lines into Latin text",
    "A visual-order CRNN-CTC recognizer feeds a rule-based syllable transliterator",
    "Training needs no real image: rendered lines in nine fonts imitate scanned print",
    "Real printed lines give 12.34% CER, while all 745 lines (20.31%) miss the 8% target",
    "Fresh pages give 8.59%, which fine-tuning on 1,199 real lines lowers by 2.97 points",
)
ACCENTS = {"ê": r"\^e", "é": r"\'e", "è": r"\`e", "á": r"\'a", "ü": r"\"u", "Ł": r"\L{}"}


def between(text: str, start: str, end: str) -> str:
    assert text.count(start) == 1 and text.count(end) >= 1, (start, end)
    a = text.index(start) + len(start)
    return text[a:text.index(end, a)]


def front_matter(source: str) -> dict:
    """Abstrak dan kata kunci dari bagian depan paper_v4 (teksnya tidak diubah)."""
    abstract = between(source, r"\sffamily\bfseries ABSTRACT} ", "\n").strip()
    keywords = between(source, r"\sffamily\bfseries INDEX TERMS} ", "\n").strip().rstrip(".")
    return {"abstract": abstract, "keywords": [k.strip() for k in keywords.split(",")]}


def body(source: str) -> str:
    """Isi naskah dari Pendahuluan sampai ucapan terima kasih, dengan perintah float dan daftar gaya CAS."""
    text = between(source, "\\vspace{10pt}\n}]\n", r"\unnumberedsection{References}")
    assert text.lstrip().startswith(r"\section{Introduction}")
    text = text.replace(r"\looseness=-1 ", "")                       # perapat halaman milik tata letak lama
    assert r"\looseness" not in text
    text = re.sub(r"^%.*\n", "", text, flags=re.M)                   # komentar kerja tata letak lama
    text = re.sub(r"\\begin\{(table|figure)(\*?)\}\[!t\]", r"\\begin{\1\2}[pos=!t]", text)
    assert "[!t]" not in text
    # cas-common memakai C untuk kolom tengah tanpa lebar; kolom tengah berlebar tetap naskah ini menjadi Y{lebar}.
    lines = []
    for line in text.split("\n"):
        if r"\begin{tabular" in line or r"\multicolumn" in line:
            line = re.sub(r"C\{", "Y{", line)
        lines.append(line)
    text = "\n".join(lines)
    assert not re.search(r"(?<![A-Za-z])C\{\d", text), "kolom C{lebar} di luar baris tabular"
    text = text.replace(r"\begin{enumerate}[label=\arabic*),leftmargin=*,labelsep=0.3em]", r"\begin{enumerate}[1)]")
    assert "label=" not in text
    text = re.sub(r"\\unnumberedsection\{([^}]*)\}\n", r"\\section*{\1}\n\\noindent ", text)   # paragraf pertama tanpa inden, seperti bagian bernomor
    assert r"\unnumberedsection" not in text
    return text.strip() + "\n"


def bib_keys(path: Path | None = None) -> list[str]:
    return re.findall(r"^@\w+\{([^,\s]+),", (path or BIB).read_text(encoding="utf-8"), flags=re.M)


def bibliography(source: str) -> str:
    """Daftar pustaka lewat BibTeX dengan gaya templat (cas-model2-names.bst). Entri di refs.bib ditulis tangan dari
    \\bibitem paper_v4, jadi kuncinya harus sama persis: rujukan baru di paper_v4 wajib ditambahkan ke refs.bib juga."""
    keys = re.findall(r"^\\bibitem\{([^}]+)\}", source, flags=re.M)
    assert keys == bib_keys(), f"refs.bib tidak sejalan dengan \\bibitem paper_v4: {sorted(set(keys) ^ set(bib_keys()))}"
    return "\\bibliographystyle{cas-model2-names}\n\\bibliography{refs}\n"


def ascii_tex(text: str) -> str:
    """Huruf beraksen ditulis sebagai perintah LaTeX: kelas CAS memuat fontenc T1 dan dibangun dengan pdfLaTeX di Elsevier."""
    for char, command in ACCENTS.items():
        text = text.replace(char, command)
    left = sorted({c for c in text if ord(c) > 127})
    assert not left, f"karakter non-ASCII yang belum dipetakan: {left}"
    return text


def preamble(columns: str) -> str:
    cls = {"double": "cas-dc", "single": "cas-sc"}[columns]
    return rf"""% DIBANGKITKAN oleh scripts/paper_cas.py dari docs/paper_v4/main.tex. Jangan disunting di sini: sunting paper_v4, lalu
% jalankan `python scripts/paper_cas.py`. Templat: Elsevier CAS 2.4 ({cls}.cls, cas-common.sty; LPPL).
% Bangun: XDG_CACHE_HOME=.tools/cache .tools/tectonic/tectonic --outdir docs/paper_cas docs/paper_cas/main.tex
% (pdfLaTeX juga bisa: pdflatex main, dua kali. Folder ini berdiri sendiri, jadi bisa diunggah utuh ke Overleaf.)
\documentclass[a4paper,fleqn]{{{cls}}}
\usepackage[numbers,sort&compress]{{natbib}}
\usepackage{{tabularx}}

% Kolom tengah berlebar tetap (C milik cas-common tidak menerima lebar) dan catatan di bawah tabel.
\newcolumntype{{Y}}[1]{{>{{\centering\arraybackslash}}p{{#1}}}}
\newcommand{{\tablenote}}[1]{{\par\vspace{{2pt}}{{\footnotesize\raggedright\noindent #1\par}}}}
\emergencystretch=1.5em   % baris yang sulit dipenggal tidak menjorok ke marjin
"""


def title_block(front: dict) -> str:
    assert all(len(h) <= 85 for h in HIGHLIGHTS), [len(h) for h in HIGHLIGHTS]
    out = [r"\begin{document}", r"\let\WriteBookmarks\relax", r"\def\floatpagepagefraction{1}", r"\def\textpagefraction{.001}", "",
           rf"\shorttitle{{{SHORT_TITLE}}}", rf"\shortauthors{{D. I. Nareswari et~al.}}", "", rf"\title [mode = title]{{{TITLE}}}", ""]
    for name in AUTHORS:
        out.append(rf"\author[1]{{{name}}}")
        if name == CORRESPONDING[0]:
            out += [r"\cormark[1]", rf"\ead{{{CORRESPONDING[1]}}}"]
        out.append("")
    out += [rf"\affiliation[1]{{organization={{{AFFILIATION}}},",
            r"            addressline={Kampus ITS Sukolilo, Jl. Raya ITS, Keputih, Sukolilo},",
            r"            city={Surabaya},", r"            postcode={60111},", r"            state={East Java},", r"            country={Indonesia}}", "",
            r"\cortext[1]{Corresponding author}", "", r"\begin{abstract}", front["abstract"], r"\end{abstract}", "",
            r"\begin{highlights}", *[rf"\item {h}" for h in HIGHLIGHTS], r"\end{highlights}", "",
            r"\begin{keywords}", " \\sep ".join(front["keywords"]), r"\end{keywords}", "", r"\maketitle", ""]
    return "\n".join(out).replace("%", r"\%").replace(r"\\%", r"\%") + "\n"


def convert(source: str, columns: str = "double") -> str:
    front = front_matter(source)
    text = preamble(columns) + "\n" + title_block(front) + body(source) + "\n" + bibliography(source) + "\n\\end{document}\n"
    return ascii_tex(text)


def install(target: Path = TARGET, template: Path = TEMPLATE) -> list[str]:
    """Berkas kelas CAS dan gambar ke folder target, supaya folder itu bisa dibangun sendiri."""
    done = []
    target.mkdir(parents=True, exist_ok=True)
    (target / "thumbnails").mkdir(exist_ok=True)
    for name in CLASS_FILES:
        if (template / name).exists():
            shutil.copyfile(template / name, target / name)
            done.append(name)
    for name in THUMBNAILS:
        if (template / "thumbnails" / name).exists():
            shutil.copyfile(template / "thumbnails" / name, target / "thumbnails" / name)
            done.append(f"thumbnails/{name}")
    for figure in sorted(SOURCE.parent.glob("fig*.png")):
        shutil.copyfile(figure, target / figure.name)
        done.append(figure.name)
    return done


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    columns = "single" if "--single" in argv else "double"
    text = convert(SOURCE.read_text(encoding="utf-8"), columns)
    files = install()
    (TARGET / "main.tex").write_text(text, encoding="utf-8")
    print(f"{TARGET / 'main.tex'}: {len(text.splitlines())} baris, {columns} kolom; disalin {len(files)} berkas pendukung")


if __name__ == "__main__":
    main()
