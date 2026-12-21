"""Daftar pustaka APA 7 (penulis-tahun) dari docs/paper_cas/refs.bib, untuk versi Machine Learning with Applications.

Tanpa biber: biblatex-apa butuh biber, yang tidak ada di mesin ini, jadi daftar pustakanya disusun di sini sebagai
lingkungan thebibliography dengan label natbib penulis-tahun (\\bibitem[{Pendek(Tahun)Panjang}]{kunci}).

Isi tiap entri = refs.bib (yang dijaga tests/test_paper_cas.py terhadap \\bibitem paper_v4). Yang ditambahkan di sini
hanya apa yang APA 7 minta dan refs.bib singkat: nama jurnal dan prosiding lengkap, penerbit prosiding, dan daftar penulis
lengkap untuk dua entri yang di refs.bib ditulis "and others" (NumPy dari Crossref 10.1038/s41586-020-2649-2; PyTorch dari
makalah NeurIPS 2019). Nama jurnal dan prosiding diambil dari metadata Crossref DOI masing-masing (2026-12-21).
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIB = ROOT / "docs" / "paper_cas" / "refs.bib"

JOURNAL = {
    "IAES Int. J. Artif. Intell.": "IAES International Journal of Artificial Intelligence",
    "JOIV: Int. J. Inform. Vis.": "JOIV: International Journal on Informatics Visualization",
    "Eng. Technol. Appl. Sci. Res.": "Engineering, Technology \\& Applied Science Research",
    "Neural Comput.": "Neural Computation",
    "IEEE Trans. Pattern Anal. Mach. Intell.": "IEEE Transactions on Pattern Analysis and Machine Intelligence",
    "Int. J. Comput. Vis.": "International Journal of Computer Vision",
    "ACM Comput. Surv.": "ACM Computing Surveys",
    "Sci. China Inf. Sci.": "Science China Information Sciences",
    "Digit. Humanities Quart.": "Digital Humanities Quarterly",
    "IEEE Trans. Inf. Theory": "IEEE Transactions on Information Theory",
    "D-Lib Mag.": "D-Lib Magazine",
    "Indones. J. Comput. Cybern. Syst.": "IJCCS (Indonesian Journal of Computing and Cybernetics Systems)",
    "Int. J. Electr. Comput. Eng.": "International Journal of Electrical and Computer Engineering",
    "Scand. J. Statist.": "Scandinavian Journal of Statistics",
}
# Prosiding: (judul lengkap, penerbit). Judul dari Crossref; penerbit = penerbit DOI.
PROCEEDINGS = {
    "nusaaksara": ("Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
                   "Association for Computational Linguistics"),
    "kesaulya2022": ("2022 International Electronics Symposium (IES)", "IEEE"),
    "nevin2024": ("2024 2nd International Conference on Technology Innovation and Its Applications (ICTIIA)", "IEEE"),
    "graves2006": ("Proceedings of the 23rd International Conference on Machine Learning", "Association for Computing Machinery"),
    "yim2021": ("Document Analysis and Recognition -- ICDAR 2021", "Springer"),
    "kesiman2018": ("2018 16th International Conference on Frontiers in Handwriting Recognition (ICFHR)", "IEEE"),
    "vaswani2017": ("Advances in Neural Information Processing Systems", "Curran Associates"),
    "gupta2016": ("2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)", "IEEE"),
    "neudecker2021": ("The 6th International Workshop on Historical Document Imaging and Processing", "Association for Computing Machinery"),
    "dror2018": ("Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
                 "Association for Computational Linguistics"),
    "yuhri2026": ("Prosiding Seminar Nasional Inovasi Teknologi (INOTEK)", ""),
    "paszke2019": ("Advances in Neural Information Processing Systems", "Curran Associates"),
    "smith2007": ("Ninth International Conference on Document Analysis and Recognition (ICDAR 2007)", "IEEE"),
    "mathew2024": ("Pattern Recognition: 27th International Conference, ICPR 2024", "Springer"),
}
EXTRA_PAGES = {"vaswani2017": "5998--6008", "paszke2019": "8024--8035"}
EXTRA_VOLUME = {"smith2007": "2"}
FULL_AUTHORS = {
    "numpy": "Harris, C. R. and Millman, K. J. and van der Walt, S. J. and Gommers, R. and Virtanen, P. and Cournapeau, D. and "
             "Wieser, E. and Taylor, J. and Berg, S. and Smith, N. J. and Kern, R. and Picus, M. and Hoyer, S. and "
             "van Kerkwijk, M. H. and Brett, M. and Haldane, A. and {Fern\\'andez del R\\'io}, J. and Wiebe, M. and Peterson, P. and "
             "G{\\'e}rard-Marchant, P. and Sheppard, K. and Reddy, T. and Weckesser, W. and Abbasi, H. and Gohlke, C. and Oliphant, T. E.",
    "paszke2019": "Paszke, A. and Gross, S. and Massa, F. and Lerer, A. and Bradbury, J. and Chanan, G. and Killeen, T. and Lin, Z. and "
                  "Gimelshein, N. and Antiga, L. and Desmaison, A. and K{\\\"o}pf, A. and Yang, E. and DeVito, Z. and Raison, M. and "
                  "Tejani, A. and Chilamkurthy, S. and Steiner, B. and Fang, L. and Bai, J. and Chintala, S.",
}
# Jenis APA untuk entri @misc (perangkat lunak, font, data, halaman wiki, pracetak).
MISC_KIND = {"harfbuzz": "Computer software", "tesstrain": "Computer software", "honocoroko": "Computer software",
             "raqm": "Computer software", "noto": "Computer font", "tuladha": "Computer font", "javanesetext": "Computer font",
             "wikimedia": "Data set", "pillow": "", "aksaradinusantara": "", "wikisource": "wiki", "glotocr2026": "arXiv"}
# Judul buku dalam huruf kalimat (APA 6.17); entri lain di refs.bib sudah berhuruf kalimat.
BOOK_TITLE = {"efron1994": "An introduction to the bootstrap", "unicode": "The Unicode standard, version 15.0.0"}
SHORT = {"tesstrain": "\\textit{tesstrain}", "wikisource": "Category:Kajawen"}
MONTHS = {"Jan.": "January", "Feb.": "February", "Mar.": "March", "Apr.": "April", "May": "May", "Jun.": "June", "Jul.": "July",
          "Aug.": "August", "Sep.": "September", "Sept.": "September", "Oct.": "October", "Nov.": "November", "Dec.": "December"}


def parse(path: Path = BIB) -> dict[str, dict]:
    entries = {}
    for chunk in re.split(r"\n(?=@)", path.read_text(encoding="utf-8")):
        m = re.match(r"@(\w+)\{(\w+),", chunk)
        if not m:
            continue
        fields, i = {"type": m.group(1).lower()}, m.end()
        for f in re.finditer(r"(\w+)\s*=\s*\{", chunk):
            depth, j = 1, f.end()
            while depth:
                depth += {"{": 1, "}": -1}.get(chunk[j], 0)
                j += 1
            fields[f.group(1).lower()] = chunk[f.end():j - 1]
        entries[m.group(2)] = fields
    return entries


def split_authors(raw: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for part in re.split(r"(\s+and\s+|[{}])", raw):
        if part == "{":
            depth += 1
        elif part == "}":
            depth -= 1
        if depth == 0 and re.fullmatch(r"\s+and\s+", part or ""):
            out.append(cur.strip())
            cur = ""
        else:
            cur += part
    out.append(cur.strip())
    return out


def group(name: str) -> bool:
    return name.startswith("{") and name.endswith("}") and "," not in name


def strip_braces(s: str) -> str:
    # {\'a} -> \'a ; {Javanese} -> Javanese (lindungan huruf besar BibTeX)
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\{([^{}]*)\}", lambda m: m.group(1) if not m.group(1).startswith("\\") else "{" + m.group(1) + "}", s)
        s = re.sub(r"(?<!\\[a-zA-Z])\{([A-Za-z0-9 .,:;'\-]+)\}", r"\1", s)
    return s


def surname(name: str) -> str:
    if group(name):
        return strip_braces(name[1:-1])
    if "," in name:
        return strip_braces(name.split(",")[0].strip())
    return strip_braces(name)


def apa_name(name: str) -> str:
    if group(name) or "," not in name:
        return strip_braces(name.strip("{}") if group(name) else name)
    last, first = [x.strip() for x in name.split(",", 1)]
    return f"{strip_braces(last)}, {strip_braces(first)}"


def author_list(names: list[str]) -> str:
    n = [apa_name(x) for x in names]
    if len(n) == 1:
        return n[0]
    if len(n) <= 20:
        return ", ".join(n[:-1]) + ", \\& " + n[-1]
    return ", ".join(n[:19]) + ", \\ldots{} " + n[-1]


def short_label(names: list[str]) -> str:
    s = [surname(x) for x in names]
    if len(s) == 1:
        return s[0]
    if len(s) == 2:
        return f"{s[0]} \\citeand{{}} {s[1]}"
    return f"{s[0]} et~al."


def long_label(names: list[str]) -> str:
    s = [surname(x) for x in names]
    return s[0] if len(s) == 1 else ", ".join(s[:-1]) + " \\citeand{} " + s[-1]


def end(s: str) -> str:
    s = s.rstrip()
    return s if s.endswith(("?", "!", ".")) else s + "."


def accessed(note: str) -> str:
    m = re.search(r"Accessed\}?\s*on:\s*(\S+)\s+(\d+),\s*(\d{4})", note or "")
    return f"Retrieved {MONTHS.get(m.group(1), m.group(1))} {m.group(2)}, {m.group(3)}, from " if m else ""


def pages(p: str) -> str:
    return p.replace("--", "--")


def doi(e: dict) -> str:
    return f" \\url{{https://doi.org/{e['doi']}}}" if e.get("doi") else ""


def reference(key: str, e: dict, year: str) -> str:
    names = split_authors(FULL_AUTHORS.get(key, e.get("author", "")))
    title = strip_braces(e.get("title", ""))
    auth = author_list(names)
    who = f"{auth}{'' if auth.endswith('.') else '.'} ({year})." if e.get("author") else ""
    title = BOOK_TITLE.get(key, title)
    kind = e["type"]
    if kind == "article":
        j = JOURNAL.get(e["journal"], e["journal"])
        vol = f", \\textit{{{e['volume']}}}" if e.get("volume") else ""
        num = f"({e['number']})" if e.get("number") else ""
        pg = f", {pages(e['pages'])}" if e.get("pages") else ""
        if key == "li2023trocr":
            pass
        return f"{who} {end(title)} \\textit{{{j}}}{vol}{num}{pg}.{doi(e)}"
    if kind == "inproceedings":
        if key == "li2023trocr":   # prosiding AAAI terbit sebagai jurnal berjilid
            return (f"{who} {end(title)} \\textit{{Proceedings of the AAAI Conference on Artificial Intelligence}}, "
                    f"\\textit{{{e['volume']}}}({e['number']}), {pages(e['pages'])}.{doi(e)}")
        if key == "kiessling2019":
            return f"{who} \\textit{{{title}}} [Paper presentation]. Digital Humanities 2019 (DH2019), Utrecht, The Netherlands."
        proc, pub = PROCEEDINGS[key]
        bits = []
        vol = e.get("volume") or EXTRA_VOLUME.get(key)
        if vol:
            bits.append(f"Vol. {vol}")
        pg = e.get("pages") or EXTRA_PAGES.get(key)
        if pg:
            bits.append(f"pp. {pages(pg)}")
        par = f" ({', '.join(bits)})" if bits else ""
        return f"{who} {end(title)} In \\textit{{{proc}}}{par}.{' ' + pub + '.' if pub else ''}{doi(e)}"
    if kind == "book":
        pub = strip_braces(e.get("publisher", ""))
        same = pub == strip_braces(e["author"].strip("{}"))
        return f"{who} \\textit{{{title}}}.{'' if same else ' ' + pub + '.'}{doi(e)}"
    # @misc
    mk = MISC_KIND[key]
    url = e.get("url", "")
    how = strip_braces(e.get("howpublished", ""))
    if mk == "arXiv":
        arx = how.split(":")[1]
        return f"{who} \\textit{{{title}}} (arXiv:{arx}). arXiv. \\url{{https://doi.org/10.48550/arXiv.{arx}}}"
    if mk == "wiki":
        return f"{title}. ({year}). In \\textit{{Wikisource}}. {accessed(e.get('note'))}\\url{{{url}}}"
    version = f" ({how[0].upper() + how[1:]})" if how.startswith("version") else ""
    bracket = f" [{mk}]" if mk else ""
    source = f" {end(how)}" if how and not how.startswith("version") else ""
    when = accessed(e.get("note")) if year == "n.d." else ""
    if not e.get("author"):   # judul di posisi penulis (APA 9.12)
        return f"\\textit{{{title}}}{version}{bracket}. ({year}).{source} {when}\\url{{{url}}}"
    return f"{who} \\textit{{{title}}}{version}{bracket}.{source} {when}\\url{{{url}}}"


def thebibliography(keys_cited: set[str] | None = None, path: Path = BIB) -> str:
    entries = parse(path)
    rows = []
    for key, e in entries.items():
        if keys_cited is not None and key not in keys_cited:
            continue
        names = split_authors(FULL_AUTHORS.get(key, e.get("author", ""))) if e.get("author") else []
        title = strip_braces(e.get("title", ""))
        sort = ([surname(x).lower().lstrip("{\\'\"") for x in names] if names else [title.lower()], e["year"], title.lower())
        rows.append((sort, key, e, names, title))
    rows.sort(key=lambda r: (r[0][0], r[0][1] == "n.d." and "0" or r[0][1], r[0][2]))
    # tahun berakhiran a, b untuk penulis dan tahun yang sama (APA 8.19)
    suffix, seen = {}, {}
    for sort, key, e, names, title in rows:
        seen.setdefault((tuple(sort[0]), e["year"]), []).append(key)
    for group_keys in seen.values():
        if len(group_keys) > 1:
            for i, k in enumerate(group_keys):
                suffix[k] = "abcdefghij"[i]
    out = ["\\begin{thebibliography}{%d}" % len(rows), "\\expandafter\\ifx\\csname url\\endcsname\\relax\\def\\url#1{\\texttt{#1}}\\fi", ""]
    for sort, key, e, names, title in rows:
        year = e["year"] + suffix.get(key, "")
        if names:
            short, long = short_label(names), long_label(names)
        else:
            short = long = SHORT[key]
        out.append(f"\\bibitem[{{{short}({year}){long}}}]{{{key}}}")
        out.append(reference(key, e, year))
        out.append("")
    out.append("\\end{thebibliography}")
    return "\n".join(out)


if __name__ == "__main__":
    print(thebibliography())
