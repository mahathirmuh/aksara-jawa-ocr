"""Paket kiriman Machine Learning with Applications (Elsevier) dalam dua versi: non-blind dan blind (double-anonymized).

Sumber tunggal tetap docs/paper_v4/main.tex: naskah CAS dibangkitkan scripts/paper_cas.py, lalu skrip ini mengubahnya menjadi
versi MLWA. Yang berubah hanya:
  - sitasi bernomor menjadi APA 7 penulis-tahun (natbib authoryear; daftar pustaka dari scripts/apa_bib.py),
  - lima penulis dengan CRediT dan surel (non-blind) atau "Anonymous Author(s)" (blind),
  - bagian akhir menurut panduan Elsevier: CRediT, kepentingan, AI generatif, ketersediaan data, pendanaan, terima kasih,
  - tautan repositori: GitHub dan Zenodo (non-blind) atau salinan anonim (blind).
Kalimat, angka, tabel, dan gambar naskah tidak diubah.

Keluaran: docs/paper_mlwa/{nonblind,blind}/ (sumber LaTeX + PDF), lalu paket berkas di docs/paper_cas_v2/<tanggal>/.
Bangun:  python scripts/paper_mlwa.py            (membangkitkan sumber dan membangun PDF dengan Tectonic)
         python scripts/paper_mlwa.py --no-build (sumber saja)
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import apa_bib  # noqa: E402
import paper_cas  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CAS = ROOT / "docs" / "paper_cas"
OUT = ROOT / "docs" / "paper_mlwa"
PACKAGE = ROOT / "docs" / "paper_cas_v2" / "21_dec_2026"
TECTONIC = ROOT / ".tools" / "tectonic" / ("tectonic.exe" if sys.platform == "win32" else "tectonic")
JOURNAL = "Machine Learning with Applications"
DATE = "21 December 2026"

GITHUB = "https://github.com/mahathirmuh/aksara-jawa-ocr"
ZENODO_DOI = "10.5281/zenodo.25484443"   # dicadangkan di draf Zenodo 25484443 (2026-12-21), belum diterbitkan
ANON_REPO = "https://anonymous.4open.science/r/aksara-jawa-ocr-FE5B/"   # dibuat 2026-12-21, berlaku sampai 21 Mei 2027
ANON_RECORD = None       # tautan pratinjau rekaman Zenodo anonim

# (nama, surel, peran CRediT). Peran CRediT = DRAF mengikuti pola kelompok yang sama; wajib dipastikan para penulis.
AUTHORS = (
    ("Dhayu Intan Nareswari", "intaandh@gmail.com",
     "Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, "
     "Writing -- original draft, Visualization"),
    ("Mahathir Muhammad", "mahathirmuhammad02@gmail.com",
     "Methodology, Software, Investigation, Data curation, Writing -- review \\& editing"),
    ("Dwi Sunaryono", "dwi.syn@its.ac.id", "Supervision, Conceptualization, Writing -- review \\& editing, Project administration"),
    ("Bilqis Amaliah", "bilqis@if.its.ac.id", "Supervision, Methodology, Writing -- review \\& editing"),
    ("Wawan Firgiawan", "7024242004@student.its.ac.id", "Validation, Writing -- review \\& editing"),
)
CORRESPONDING = "Dwi Sunaryono"
DEPARTMENT = "Department of Informatics"
AFFILIATION = ("Department of Informatics, Faculty of Intelligent Electrical and Informatics Technology, "
               "Institut Teknologi Sepuluh Nopember (ITS)")
ADDRESS = "Kampus ITS Sukolilo, Jl. Raya ITS, Keputih, Sukolilo"

COMPETING = ("The authors declare that they have no known competing financial interests or personal relationships that could have "
             "appeared to influence the work reported in this paper.")
FUNDING = ("This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit "
           "sectors.")
GENAI = ("During the preparation of this work, the authors used Claude (Anthropic) under their direction for software development, "
         "data analysis, the page-level classification of print and handwriting, the visual checks of the font rendering and of "
         "the \\textit{Kajawen} labels, and drafting and editing of the manuscript. The use of vision-language models as compared "
         "recognizers is described in the main text. After using this tool, the authors reviewed, verified and edited the code, "
         "data, results and manuscript as needed and take full responsibility for the content of the published article.")
ACK = ("The authors thank the authors of the NusaAksara benchmark for the test data, the Wikisource volunteers who transcribed "
       "\\textit{Kajawen}, the maintainers of the fonts used in this study and the readers of Javanese script who sorted the "
       "pages, audited the labels and labeled the gold subset.")
SUPPLEMENT = ("The supplementary material available online with this article gives the model and training details, the fonts, "
              "augmentations and spelling rules of the synthetic data, the construction and checks of the evaluation data and "
              "additional results.")


def data_availability(blind: bool) -> str:
    if blind:
        repo = (f"\\url{{{ANON_REPO}}}" if ANON_REPO else "an anonymized repository (link withheld for review)")
        record = (f"\\href{{{ANON_RECORD}}}{{\\nolinkurl{{an anonymized Zenodo record}}}}" if ANON_RECORD
                  else "an anonymized Zenodo record")
        code = f"The code is available at {repo} for review."
        archive = f"The same release, with the weights and the line sets, is archived in {record}."
    else:
        code = f"The code is available at \\url{{{GITHUB}}}."
        archive = (f"The release is archived on Zenodo at \\url{{https://doi.org/{ZENODO_DOI}}}." if ZENODO_DOI
                   else "The release is archived on Zenodo.")
    return " ".join([
        "The code, the weights of the proposed recognizer and the two \\textit{Kajawen} line sets are publicly available.", code,
        "It includes the synthetic data generator and all training and evaluation scripts. Its \\texttt{kajawen-lines} folder holds "
        "the \\textit{Kajawen} development and test sets, a manifest that gives every crop one final status and its role, the "
        "fine-tuning and validation splits, the verdicts of the label audit, the gold subset, the tooling and the reading of every "
        "crop by every model. For NusaAksara it gives the edit counts of every model on every line, without the text. The weights "
        "of the proposed recognizer are in its \\texttt{weights} folder with a model card, under the CC BY-NC 4.0 license.", archive,
        "The NusaAksara images, the extra fonts and Javanese Text cannot be redistributed.", SUPPLEMENT])


# ---------------------------------------------------------------------------------------------- sitasi penulis-tahun
def cite_surnames(entries: dict) -> dict[str, list[str]]:
    out = {}
    for key, e in entries.items():
        names = apa_bib.split_authors(apa_bib.FULL_AUTHORS.get(key, e.get("author", ""))) if e.get("author") else []
        out[key] = [apa_bib.surname(n) for n in names]
    return out


def ascii_name(s: str) -> str:
    return re.sub(r"\\['\"`^~]\{?(\w)\}?|[{}]", r"\1", s)


def convert_cites(text: str, entries: dict, log: list[str] | None = None) -> str:
    """\\cite -> \\citet (penulis disebut di kalimat) atau \\citep (di dalam kurung), menurut APA 7."""
    sur = {k: [ascii_name(x) for x in v] for k, v in cite_surnames(entries).items()}
    log = [] if log is None else log

    def owner(name: str, second: str | None, keys: list[str]) -> str | None:
        for k in keys:
            s = sur.get(k, [])
            if s and s[0] == name and (second is None or (len(s) > 1 and s[1] == second)):
                return k
        return None

    # 1) nama langsung diikuti \cite (teks dan Tabel 1): "Dewa et al.~\cite{dewa2018} (2018)" -> "\citet{dewa2018}"
    def adjacent(m):
        name, second, keys = m.group(1), m.group(3), m.group(4).split(",")
        if owner(name, second, keys):
            log.append(f"citet  {m.group(0)[:70]}")
            return f"\\citet{{{m.group(4)}}}"
        if m.group(5):   # "NusaAksara~\cite{x} (2025)": nama karya, bukan penulis
            return f"{m.group(1)}{m.group(2) or ''} \\citep{{{m.group(4)}}}"
        return m.group(0)
    text = re.sub(r"\b([A-Z][\w-]+)( et al\.| and ([A-Z][\w-]+))?~\\cite\{([^}]+)\}( \(\d{4}\))?", adjacent, text)

    # 2) kepemilikan: "Holm's method~\cite{holm1979}" -> "Holm's (\citeyear{holm1979}) method"
    def possessive(m):
        if owner(m.group(1), None, [m.group(3)]):
            log.append(f"citeyr {m.group(0)}")
            return f"{m.group(1)}'s (\\citeyear{{{m.group(3)}}}) {m.group(2)}"
        return m.group(0)
    text = re.sub(r"\b([A-Z]\w+)'s (\w+)~\\cite\{(\w+)\}", possessive, text)

    # 3) nama di awal kalimat, \cite di akhir kalimat yang sama paragraf
    pat = re.compile(r"\b([A-Z][\w-]+) (et al\.|and ([A-Z][\w-]+))(?!~\\cite)")
    pos = 0
    while True:
        m = pat.search(text, pos)
        if not m:
            break
        para_end = text.find("\n\n", m.end())
        para_end = len(text) if para_end < 0 else para_end
        nxt = pat.search(text, m.end())
        limit = min(para_end, nxt.start() if nxt else para_end)
        c = re.compile(r"~\\cite\{([^}]+)\}").search(text, m.end(), limit)
        k = owner(m.group(1), m.group(3), c.group(1).split(",")) if c else None
        if not k:
            pos = m.end()
            continue
        rest = [x for x in c.group(1).split(",") if x != k]
        tail = f"~\\citep{{{','.join(rest)}}}" if rest else ""
        log.append(f"citet  {m.group(0)} ... {c.group(0)}")
        text = text[:c.start()] + tail + text[c.end():]
        text = text[:m.start()] + f"\\citet{{{k}}}" + text[m.end():]
        pos = m.start() + 8
    # 4) sisanya di dalam kurung
    return text.replace("\\cite{", "\\citep{")


CITE_WRAPPERS = r"""
% APA 7: "and" di sitasi naratif, "&" di dalam kurung (label natbib memakai \citeand).
\newcommand{\citeand}{and}
\let\NATcitep\citep
\let\NATcitet\citet
\renewcommand{\citep}{\def\citeand{\&}\NATcitep}
\renewcommand{\citet}{\def\citeand{and}\NATcitet}
"""


# ---------------------------------------------------------------------------------------------------- naskah
def front(blind: bool) -> str:
    out = []
    if blind:
        out += [r"\author[1]{Anonymous Author(s)}", r"\affiliation[1]{organization={Anonymous Institution (removed for double-anonymized peer review)}}", ""]
        return "\n".join(out)
    for name, mail, credit in AUTHORS:
        out.append(rf"\author[1]{{{name}}}")
        if name == CORRESPONDING:
            out.append(r"\cormark[1]")
        out += [rf"\ead{{{mail}}}", rf"\credit{{{credit}}}", ""]
    out += [rf"\affiliation[1]{{organization={{{AFFILIATION}}},", rf"            addressline={{{ADDRESS}}},",
            r"            city={Surabaya},", r"            postcode={60111},", r"            state={East Java},",
            r"            country={Indonesia}}", "", r"\cortext[1]{Corresponding author.}", ""]
    return "\n".join(out)


def end_matter(blind: bool) -> str:
    parts = []
    if not blind:
        parts += ["% Pernyataan kontribusi penulis (CRediT)", r"\printcredits", ""]
    parts += [r"\section*{Declaration of competing interest}", COMPETING, "",
              r"\section*{Declaration of generative AI and AI-assisted technologies in the writing process}", GENAI, "",
              r"\section*{Data availability}", data_availability(blind), ""]
    if not blind:
        parts += [r"\section*{Funding}", FUNDING, "", r"\section*{Acknowledgments}", ACK, ""]
    return "\n".join(parts)


def manuscript(blind: bool, log: list[str] | None = None) -> str:
    cas = (CAS / "main.tex").read_text(encoding="utf-8")
    entries = apa_bib.parse()
    # preamble
    cas = cas.replace(r"\usepackage[numbers,sort&compress]{natbib}", r"\usepackage[authoryear,round]{natbib}" + "\n" + CITE_WRAPPERS.strip())
    head = ("% DIBANGKITKAN oleh scripts/paper_mlwa.py dari docs/paper_cas/main.tex (yang dibangkitkan dari docs/paper_v4/main.tex).\n"
            f"% Versi {'BLIND (double-anonymized)' if blind else 'non-blind'} untuk {JOURNAL}. Jangan disunting di sini.\n")
    cas = re.sub(r"\A(%.*\n)+", head, cas)
    # penulis
    a, b = cas.index(r"\author[1]"), cas.index(r"\begin{abstract}")
    cas = cas[:a] + front(blind) + "\n" + cas[b:]
    cas = re.sub(r"\\shortauthors\{[^}]*\}", r"\\shortauthors{Anonymous et~al.}" if blind else r"\\shortauthors{D. I. Nareswari et~al.}", cas)
    # bagian akhir: ketersediaan data dan terima kasih lama diganti blok Elsevier
    a = cas.index(r"\section*{Data and Code Availability}")
    b = cas.index(r"\bibliographystyle")
    cas = cas[:a] + end_matter(blind) + "\n" + cas[b:]
    # sitasi dan daftar pustaka
    body_start = cas.index(r"\maketitle")
    cas = cas[:body_start] + convert_cites(cas[body_start:], entries, log)
    # sebelum halaman pertama (Highlights) dikirim: xdvipdfmx menulis info PDF pada halaman pertama
    mt = cas.index(r"\begin{document}") + len(r"\begin{document}")
    cas = cas[:mt] + "\n" + pdfinfo(blind, paper_cas.TITLE) + cas[mt:]
    cited = set()
    for m in re.finditer(r"\\cite(?:p|t|year)\{([^}]+)\}", cas):
        cited |= set(m.group(1).split(","))
    unknown = cited - set(entries)
    assert not unknown, unknown
    cas = re.sub(r"\\bibliographystyle\{[^}]*\}\n\\bibliography\{[^}]*\}", lambda _: apa_bib.thebibliography(cited), cas)
    assert r"\cite{" not in cas
    if blind:
        leak = [w for w in ("Nareswari", "Mahathir", "Sunaryono", "Amaliah", "Firgiawan", "Sepuluh Nopember", "its.ac.id",
                            "mahathirmuh", "github.com/mahathirmuh") if w in cas]
        assert not leak, leak
    return cas


# ------------------------------------------------------------------------------------------- halaman judul dan lainnya
def title_page() -> str:
    names = ", ".join(rf"{n}\textsuperscript{{a{',*' if n == CORRESPONDING else ''}}}" for n, _, _ in AUTHORS)
    credit = " ".join(rf"\textbf{{{n}:}} {c}." for n, _, c in AUTHORS)
    mails = ", ".join(rf"\href{{mailto:{m}}}{{{m}}} ({n})" for n, m, _ in AUTHORS)
    return rf"""% DIBANGKITKAN oleh scripts/paper_mlwa.py. Halaman judul (berkas terpisah dari naskah anonim).
\documentclass[11pt,a4paper]{{article}}
\usepackage[margin=2.5cm]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage[hidelinks]{{hyperref}}
\hypersetup{{pdftitle={{{paper_cas.TITLE}}}, pdfauthor={{{'; '.join(n for n, _, _ in AUTHORS)}}}}}
\setlength{{\parindent}}{{0pt}}\setlength{{\parskip}}{{6pt}}
\begin{{document}}
{{\Large\bfseries {paper_cas.TITLE}\par}}
\vspace{{10pt}}
{names}

\textsuperscript{{a}}{AFFILIATION}, {ADDRESS}, Surabaya, 60111, East Java, Indonesia

\section*{{CRediT authorship contribution statement}}
{credit}

\section*{{Declaration of competing interest}}
{COMPETING}

\section*{{Funding}}
{FUNDING}

\section*{{Acknowledgments}}
{ACK}

\vfill
\textsuperscript{{*}}Corresponding author.\\
Email addresses: {mails}
\end{{document}}
"""


def highlights_tex(blind: bool) -> str:
    items = "\n".join(rf"\item {h.replace('%', chr(92) + '%')}" for h in paper_cas.HIGHLIGHTS)
    return rf"""% DIBANGKITKAN oleh scripts/paper_mlwa.py.
\documentclass[11pt,a4paper]{{article}}
\usepackage[margin=2.5cm]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\pagestyle{{empty}}
\begin{{document}}
{{\Large\bfseries Highlights\par}}\vspace{{8pt}}
{{\bfseries {paper_cas.TITLE}\par}}
\begin{{itemize}}
{items}
\end{{itemize}}
\end{{document}}
"""



def pdfinfo(blind: bool, title: str) -> str:
    """Metadata PDF eksplisit: kelas CAS mengisi pdfauthor sendiri dan hasilnya rusak (karakter acak)."""
    author = "" if blind else "; ".join(n for n, _, _ in AUTHORS)
    return rf"\hypersetup{{pdftitle={{{title}}}, pdfauthor={{{author}}}, pdfsubject={{}}, pdfkeywords={{}}}}"

def highlights_docx(path: Path, blind: bool) -> None:
    import docx
    doc = docx.Document()
    doc.add_heading("Highlights", level=1)
    doc.add_paragraph(paper_cas.TITLE).runs[0].bold = True
    for h in paper_cas.HIGHLIGHTS:
        doc.add_paragraph(h, style="List Bullet")
    core = doc.core_properties
    core.author = ""
    core.last_modified_by = ""
    core.title = "Highlights"
    core.comments = ""
    doc.save(path)


def supplementary(blind: bool) -> str:
    body = OUT / "supplementary_body.tex"
    overview = OUT / "supplementary_overview.tex"
    entries = apa_bib.parse()
    text = body.read_text(encoding="utf-8")
    text = convert_cites(text, entries)
    cited = set()
    for m in re.finditer(r"\\cite(?:p|t|year)\{([^}]+)\}", text):
        cited |= set(m.group(1).split(","))
    repo = (ANON_REPO or "the anonymized repository") if blind else GITHUB
    record = (ANON_RECORD or "the anonymized Zenodo record") if blind else (f"https://doi.org/{ZENODO_DOI}" if ZENODO_DOI else "the Zenodo record")
    authors = front(blind)
    bib = apa_bib.thebibliography(cited) if cited else ""
    return rf"""% DIBANGKITKAN oleh scripts/paper_mlwa.py dari docs/paper_mlwa/supplementary_body.tex. Jangan disunting di sini.
\documentclass[a4paper,fleqn]{{cas-sc}}
\usepackage[authoryear,round]{{natbib}}
{CITE_WRAPPERS.strip()}
\usepackage{{tabularx}}
\newcolumntype{{Y}}[1]{{>{{\centering\arraybackslash}}p{{#1}}}}
\newcommand{{\tablenote}}[1]{{\par\vspace{{2pt}}{{\footnotesize\raggedright\noindent #1\par}}}}
\newcommand{{\coderepo}}{{\url{{{repo}}}}}
\newcommand{{\datarecord}}{{{record if record.startswith('the') else chr(92) + 'url{' + record + '}'}}}
\renewcommand{{\thesection}}{{S\arabic{{section}}}}
\renewcommand{{\thetable}}{{S\arabic{{table}}}}
\renewcommand{{\thefigure}}{{S\arabic{{figure}}}}
\emergencystretch=1.5em
\begin{{document}}
\let\WriteBookmarks\relax
\def\abstractname{{O\,V\,E\,R\,V\,I\,E\,W}}
\shorttitle{{Supplementary material}}
\shortauthors{{{'Anonymous et~al.' if blind else 'D. I. Nareswari et~al.'}}}
\title[mode=title]{{Supplementary Material for ``{paper_cas.TITLE}''}}
{authors}
\begin{{abstract}}
{overview.read_text(encoding='utf-8').strip()}
\end{{abstract}}
\maketitle
{pdfinfo(blind, "Supplementary material: " + paper_cas.TITLE)}

{text}

{bib}
\end{{document}}
"""


def cover_letter() -> str:
    """Cover letter, modeled on the reference package (the same letter in both versions; it is not sent to reviewers)."""
    title = paper_cas.TITLE.replace("–", "--")
    return rf"""% DIBANGKITKAN oleh scripts/paper_mlwa.py. Surat pengantar (sama untuk versi blind dan non-blind).
\documentclass[11pt,a4paper]{{article}}
\usepackage[margin=2cm,top=1.8cm,bottom=1.8cm]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage[hidelinks]{{hyperref}}
\hypersetup{{pdftitle={{}}, pdfauthor={{}}}}
\setlength{{\parindent}}{{0pt}}\setlength{{\parskip}}{{5pt}}
\pagestyle{{empty}}
\begin{{document}}
\begin{{flushleft}}
Dr. Dwi Sunaryono\\
{DEPARTMENT}, Institut Teknologi Sepuluh Nopember\\
Surabaya 60111, Indonesia\\
Email: dwi.syn@its.ac.id
\end{{flushleft}}

{DATE}

Editor-in-Chief\\
{JOURNAL}

Dear Editor-in-Chief:

I wish to submit an original research paper entitled \textit{{{title}}} for consideration for publication in {JOURNAL}.

The paper addresses a practical problem in digitizing written heritage. Most printed Javanese script exists only as images,
which search systems, translation systems and readers who do not know the script cannot use, and labeled real lines for
training are scarce. We propose a segmentation-free pipeline from a line image to Latin text that needs no real image for
training. A CRNN-CTC recognizer, trained on lines rendered in visual order with nine fonts, random syllable spacing,
standard spelling and degradations that imitate scanned print, feeds a rule-based syllable transliterator. Scoring each
real line both in script and in Latin letters separates recognition errors from transliteration errors. On the 308 printed
lines of the NusaAksara development benchmark, the character error rate (CER) is 12.34\% in script and 19.30\% in Latin
letters. On fresh pages of a 1927--1928 magazine, the 1,758 lines kept by a label aligner give 8.59\% (spaces ignored), and
fine-tuning on 1,199 real lines of other pages lowers this by 2.97 points against matched controls. Over three seeds at
equal budgets, the data recipe lowers the printed-line CER from 89.51\% to 15.97\%.

The study fits the scope of {JOURNAL} as an application paper in computer vision and natural language processing: it
shows how machine learning solves a practical problem for a low-resource script and gives a data and evaluation recipe
that others can replicate. NusaAksara is treated as a development benchmark, and the fresh magazine pages serve as the
untouched test. Findings that do not establish an advantage are reported with their uncertainty, including the all-line
CER of 20.31\% that misses the 8\% target set beforehand, the small and sign-changing difference between visual and
logical order, and the competitive result of the kraken toolkit trained on the same data. A supplementary file gives the
training details, the label checks and the additional results.

The manuscript is original, has not been published before, and is not under consideration elsewhere. All authors have
approved the submission and declare no competing interests. The use of generative AI during the research and the writing
is disclosed in the manuscript. Code, the recognizer weights and the two released magazine line sets with their labels are
available through the repositories named under Data availability, and the anonymized manuscript refers to anonymized copies
of the code repository and of the archived release. The NusaAksara images are used under their non-commercial license and
are not redistributed.

Thank you for your consideration. I look forward to hearing from you.

Sincerely,

Dr. Dwi Sunaryono\\
Corresponding Author\\
{DEPARTMENT}, Institut Teknologi Sepuluh Nopember\\
dwi.syn@its.ac.id
\end{{document}}
"""


PACKAGE_NAMES = {
    False: {"cover": "01_cover_letter.pdf", "title": "02_title_page.pdf", "hl_docx": "03_highlights.docx",
            "hl_pdf": "03_highlights.pdf", "main": "04_manuscript.pdf", "supp": "05_supplementary_material.pdf",
            "zip": "06_latex_source.zip"},
    True: {"cover": "01_cover_letter.pdf", "title": "02_title_page.pdf", "hl_docx": "03_highlights.docx",
           "hl_pdf": "03_highlights.pdf", "main": "04_manuscript_anonymized.pdf",
           "supp": "05_supplementary_material_anonymized.pdf", "zip": "06_latex_source_anonymized.zip"},
}
IDENTITY = ("nareswari", "mahathir", "sunaryono", "amaliah", "firgiawan", "affandi", "sepuluh nopember", "surabaya",
            "its.ac.id", "gmail", "mahathirmuh", "intaandh", "hendri", "giga-rtx5090", "mti-pc-122", "dwi.syn")


def leaks(text: str) -> list[str]:
    low = text.lower()
    return [w for w in IDENTITY if w in low]


def package() -> Path:
    """Menyusun paket kiriman dua versi di PACKAGE/{non_blind,blind} dan memeriksa versi blind dari jejak identitas."""
    import pymupdf
    nb, bl = OUT / "nonblind", OUT / "blind"
    shared = OUT / "shared"
    for blind in (False, True):
        names = PACKAGE_NAMES[blind]
        src = bl if blind else nb
        dest = PACKAGE / ("blind" if blind else "non_blind")
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        copies = {"cover": shared / "cover_letter.pdf", "title": nb / "title_page.pdf",
                  "hl_docx": shared / "highlights.docx", "hl_pdf": src / "highlights.pdf",
                  "main": src / ("main_mlwa_blind.pdf" if blind else "main_mlwa.pdf"),
                  "supp": src / ("supplementary_blind.pdf" if blind else "supplementary.pdf")}
        for k, f in copies.items():
            shutil.copyfile(f, dest / names[k])
        # sumber LaTeX: hanya berkas yang dipakai naskah dan suplemen; komentar kepala dibuang
        tex = [src / ("main_mlwa_blind.tex" if blind else "main_mlwa.tex"),
               src / ("supplementary_blind.tex" if blind else "supplementary.tex")]
        with zipfile.ZipFile(dest / names["zip"], "w", zipfile.ZIP_DEFLATED) as z:
            for t in tex:
                body = "\n".join(l for l in t.read_text(encoding="utf-8").splitlines() if not l.startswith("% DIBANGKITKAN")
                                 and not l.startswith("% Versi "))
                z.writestr(t.name, body + "\n")
            for f in paper_cas.CLASS_FILES:
                if (src / f).exists() and not f.endswith(".bst"):
                    z.write(src / f, f)
            for f in sorted(src.glob("fig*.png")):
                z.write(f, f.name)
            for f in sorted((src / "thumbnails").glob("*")):
                z.write(f, "thumbnails/" + f.name)
        if blind:
            bad = []
            for k in ("hl_pdf", "main", "supp"):
                d = pymupdf.open(dest / names[k])
                meta = " ".join(str(v) for v in d.metadata.values() if v)
                hit = leaks("".join(pg.get_text() for pg in d) + " " + meta)
                if hit:
                    bad.append((names[k], hit))
            import docx
            dx = docx.Document(dest / names["hl_docx"])
            cp = dx.core_properties
            hit = leaks(" ".join(par.text for par in dx.paragraphs) + " " + " ".join(
                str(x or "") for x in (cp.author, cp.last_modified_by, cp.title, cp.comments)))
            if hit:
                bad.append((names["hl_docx"], hit))
            with zipfile.ZipFile(dest / names["zip"]) as z:
                for n in z.namelist():
                    data = z.read(n)
                    if n.endswith((".tex", ".cls", ".sty")):
                        hit = leaks(data.decode("utf-8", "replace"))
                        if hit:
                            bad.append((n, hit))
            assert not bad, f"jejak identitas di paket blind: {bad}"
    return PACKAGE


# ------------------------------------------------------------------------------------------------------- bangun
def tectonic(tex: Path) -> Path:
    env = dict(__import__("os").environ, XDG_CACHE_HOME=str(ROOT / ".tools" / "cache"))
    r = subprocess.run([str(TECTONIC), "--keep-logs", "--outdir", str(tex.parent), str(tex)], env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        sys.exit(f"Tectonic gagal untuk {tex}:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return tex.with_suffix(".pdf")


def write_variant(blind: bool, build: bool) -> dict:
    name = "blind" if blind else "nonblind"
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    for f in paper_cas.CLASS_FILES + tuple(p.name for p in CAS.glob("fig*.png")):
        if (CAS / f).exists():
            shutil.copyfile(CAS / f, d / f)
    (d / "thumbnails").mkdir(exist_ok=True)
    for f in (CAS / "thumbnails").glob("*"):
        shutil.copyfile(f, d / "thumbnails" / f.name)
    log: list[str] = []
    main = d / ("main_mlwa_blind.tex" if blind else "main_mlwa.tex")
    main.write_text(manuscript(blind, log), encoding="utf-8")
    files = {"main": main, "highlights_tex": d / "highlights.tex"}
    (d / "highlights.tex").write_text(highlights_tex(blind), encoding="utf-8")
    if (OUT / "supplementary_body.tex").exists():
        sup = d / ("supplementary_blind.tex" if blind else "supplementary.tex")
        sup.write_text(supplementary(blind), encoding="utf-8")
        files["supplementary"] = sup
    if not blind:
        (d / "title_page.tex").write_text(title_page(), encoding="utf-8")
        files["title_page"] = d / "title_page.tex"
    if blind:  # Highlights tanpa nama penulis: satu berkas untuk kedua versi
        highlights_docx(OUT / "shared" / "highlights.docx", blind=True)
    if build:
        for k, tex in list(files.items()):
            files[k + "_pdf"] = tectonic(tex)
    (d / "cite_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    return files


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    build = "--no-build" not in argv
    shared = OUT / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    (shared / "cover_letter.tex").write_text(cover_letter(), encoding="utf-8")
    for blind in (False, True):
        files = write_variant(blind, build)
        print("blind" if blind else "non-blind", {k: str(v.relative_to(ROOT)) for k, v in files.items()})
    if build:
        tectonic(shared / "cover_letter.tex")
        print("paket:", package().relative_to(ROOT))


if __name__ == "__main__":
    main()
