"""Salinan repo tanpa identitas penulis untuk penelaahan buta ganda, dan paket unggah Zenodo.

    python scripts/make_anonymous.py                 # dari commit HEAD (bawaan)
    python scripts/make_anonymous.py --worktree      # dari berkas kerja (terlacak + berkas baru yang tidak diabaikan)
    python scripts/make_anonymous.py --scan DIR      # hanya pindai kebocoran sebuah folder

Keluaran (semuanya di out/anon/, diabaikan git):
    aksara-jawa-ocr-anon/            salinan teranonimkan
    aksara-jawa-ocr-anon.zip         salinan itu dalam satu zip
    zenodo_anon_upload/              zip di atas + README_ANON.md untuk rekaman Zenodo anonim
    zenodo_anon_metadata.json        metadata rekaman anonim (pencipta "Anonymous")
    zenodo_nonblind_upload/          zip repo terbuka (tanpa catatan internal dan berkas pihak ketiga) untuk rekaman publik

Isi hanya diambil dari git (`git archive` atau `git ls-files`), jadi berkas yang diabaikan git tidak pernah ikut. Berkas
internal dibuang (EXCLUDE), istilah identitas di berkas teks diganti (REPLACE), lalu seluruh pohon dipindai ulang:
berkas teks dengan regex, berkas biner dengan bentuk harfiah tiap pola dalam UTF-8 dan UTF-16, nama jalur ikut
diperiksa. Skrip keluar dengan kode 1 bila masih ada yang bocor.

Istilah pribadi yang tidak boleh ditulis di repo publik ini (mis. alamat surel pribadi) diberikan lewat variabel
lingkungan ANON_EXTRA_TERMS (dipisah koma): ikut diganti dan ikut dipindai, tetapi tidak pernah tersimpan di berkas.
"""
from __future__ import annotations

import argparse
import fnmatch
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "anon"
NAME = "aksara-jawa-ocr-anon"
TOKEN = "ANONYMIZED"

TITLE = ("Visual-Order CRNN-CTC Recognition and Rule-Based Transliteration for Printed Javanese Script Lines "
         "Using Synthetic Training Data")

# Berkas yang dibuang dari salinan anonim (pola fnmatch atas jalur relatif berpemisah "/").
EXCLUDE = [
    "CLAUDE.md",                       # catatan kerja internal: nama, akun, mesin, keputusan
    "CITATION.cff", ".zenodo.json",    # metadata penulis
    "*Review*.pdf", "Tanggapan_*.pdf", "04_OCR_Aksara_Jawa.pdf",   # laporan penelaahan internal dan surat tanggapan
    "Character recognition system for pegon typed manuscript.pdf",  # artikel pihak ketiga
    "a_clean_vector_style_app_icon_logo_on_a_white_very.png",       # gambar lepas di akar repo
    "docs/tanggapan/*",                # sumber surat tanggapan (bernama penulis)
    "docs/paper/*", "docs/paper_baru/*", "docs/paper_final/*",     # versi naskah lama (bernama penulis)
    "docs/paper_cas/*", "docs/paper_cas_v2/*", "docs/paper_v4/*",  # naskah; versi buta diserahkan terpisah
    "docs/paper_mlwa/*",
    "docs/PENJELASAN-PAPER.md", "docs/PRESENTASI*.md", "docs/TANYA-JAWAB.md",  # bahan presentasi bernama penulis
    "scripts/paper_cas.py", "scripts/paper_mlwa.py",   # pembangkit naskah (memuat daftar penulis)
    "scripts/make_anonymous.py", "tests/test_make_anonymous.py",  # alat ini sendiri memuat daftar istilah identitas
    "tests/test_paper_cas.py", "tests/test_paper_mlwa.py",       # test pembangkit naskah yang dibuang di atas
    "*.DS_Store",
]

# Paket Zenodo publik: repo terbuka tanpa catatan internal dan tanpa berkas pihak ketiga.
EXCLUDE_NONBLIND = [
    "CLAUDE.md",
    "*Review*.pdf", "Tanggapan_*.pdf", "04_OCR_Aksara_Jawa.pdf",
    "Character recognition system for pegon typed manuscript.pdf",
    "docs/paper_cas_v2/*",  # review, paket kiriman (naskah diserahkan ke jurnal, bukan bagian rilis kode),
                            # paket contoh kelompok lain, catatan sesi browser
    "docs/tanggapan/*",
    "*.DS_Store",
]

AUTHOR_LIST = (r"Dhayu Intan Nareswari,? (?:and )?Mahathir Muhammad(?:, Dwi Sunaryono)?(?:, Bilqis Amaliah)?"
               r"(?:,? (?:and )?Wawan Firgiawan)?")
CITE_LIST = (r"Nareswari, D\.\s*I\.,\s*Muhammad, M\.(?:,\s*Sunaryono, D\.)?(?:,\s*Amaliah, B\.)?"
             r"(?:,\s*&?\s*Firgiawan, W\.)?")

# (pola, pengganti); diterapkan berurutan, tidak peka huruf besar-kecil.
REPLACE: list[tuple[str, str]] = [
    (AUTHOR_LIST, "Anonymous Authors"),
    (CITE_LIST, "Anonymous Authors"),
    (r"https?://github\.com/mahathirmuh/aksara-jawa-ocr(?:\.git)?", "https://" + TOKEN),
    (r"github\.com/mahathirmuh/aksara-jawa-ocr(?:\.git)?", TOKEN),
    (r"/home/s2_giga/mahathir/trial/aksara-jawa-ocr", "/path/to/aksara-jawa-ocr"),
    (r"/home/s2_giga/mahathir", "/home/anonymous"),
    (r"[A-Za-z]:[\\/]+S2[\\/]+Metodologi_Penelitian[\\/]+aksara-jawa-ocr", "/path/to/aksara-jawa-ocr"),
    (r"Metodologi_Penelitian", "anonymous"),
    (r"[\w.+-]+@(?:student\.|if\.)?its\.ac\.id", "anonymous@example.org"),
    (r"[\w.+-]*mahathir[\w.+-]*@gmail\.com", "anonymous@example.org"),
    (r"mahathir-aksara-ocr", "aksara-ocr"),
    (r"s2_giga", "anonymous"),
    (r"giga-rtx5090", TOKEN + "-host"),
    (r"MTI-PC-122", TOKEN + "-host"),
    (r"mti-aiproject", "anonymous"),
    (r"\bhendri\b", "anonymous"),
    (r"\bitsupport\b", "anonymous"),
    (r"Faculty of Intelligent Electrical and Informatics Technology,?\s*", ""),
    (r"Department of Informatics(?: Engineering)?", TOKEN),
    (r"Surabaya,?\s*60111", TOKEN),
    (r"Institut Teknologi Sepuluh Nopember(?:\s*\(ITS\))?", TOKEN),
    (r"Sepuluh Nopember", TOKEN),
    (r"Dhayu Intan Nareswari|Mahathir Muhammad|Dwi Sunaryono|Bilqis Amaliah|Wawan Firgiawan", TOKEN),
    (r"mahathirmuh|DhayuIntan", TOKEN),
    (r"\b(?:Nareswari|Mahathir|Dhayu|Sunaryono|Amaliah|Bilqis|Firgiawan|Affandi)\b", TOKEN),    (r"(?<=ANONYMIZED, )Surabaya", TOKEN),  # sisa afiliasi sesudah nama lembaga diganti
]

# Pola kebocoran yang dipindai sesudah penggantian (teks, nama jalur, dan bait biner). Hanya huruf, angka, titik,
# tanda hubung, garis bawah, spasi, dan \b, supaya bentuk harfiahnya bisa dicari di berkas biner.
LEAK = [
    r"nareswari", r"mahathir", r"dhayu", r"sunaryono", r"amaliah", r"bilqis", r"firgiawan", r"affandi",
    r"wawan firgiawan", r"dwi\.syn", r"its\.ac\.id", r"sepuluh nopember", r"giga-rtx5090", r"s2_giga",
    r"mti-aiproject", r"mti-pc-122", r"\bhendri\b", r"itsupport", r"metodologi_penelitian",
    r"\bMuhammad\b", r"surabaya", r"department of informatics",
]

# Kata yang sah muncul sebagai contoh bahasa (bukan afiliasi): pola LEAK -> berkas yang dikecualikan.
LEAK_ALLOWED = {
    "surabaya": {"web/tests/Feature/TerjemahanTest.php", "web/tests/Unit/AksaraWriterTest.php", "web/tools/dictionaries.py"},
}


def extra_terms() -> list[str]:
    raw = os.environ.get("ANON_EXTRA_TERMS", "")
    return [t.strip() for t in raw.split(",") if t.strip()]


def excluded(rel: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatchcase(rel, p) or fnmatch.fnmatchcase(Path(rel).name, p) for p in patterns)


def is_text(data: bytes) -> bool:
    if b"\x00" in data[:8192]:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def anonymize_text(text: str, extra: list[str] | None = None) -> str:
    for pat, rep in REPLACE:
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)
    for term in extra or []:
        text = re.sub(re.escape(term), TOKEN, text, flags=re.IGNORECASE)
    return text


def leak_patterns(extra: list[str] | None = None) -> list[re.Pattern]:
    pats = [re.compile(p, re.IGNORECASE) for p in LEAK]
    pats += [re.compile(re.escape(t.lower()), re.IGNORECASE) for t in extra or []]
    return pats


def literal(pattern: str) -> str:
    """Bentuk harfiah sebuah pola kebocoran (tanpa \\b dan tanpa escape), untuk pencarian di bait biner."""
    return re.sub(r"\\(.)", lambda m: "" if m.group(1) == "b" else m.group(1), pattern).lower()


def leaks_in_bytes(data: bytes, pats: list[re.Pattern]) -> list[str]:
    """Pola yang muncul di sebuah berkas. Teks UTF-8 diperiksa dengan regex; berkas biner dicari bentuk harfiahnya
    dalam ASCII/UTF-8 dan UTF-16 LE/BE (huruf ASCII dikecilkan dulu)."""
    if is_text(data):
        text = data.decode("utf-8")
        return [p.pattern for p in pats if p.search(text)]
    low = data.lower()
    hits = []
    for p in pats:
        lit = literal(p.pattern)
        if any(enc in low for enc in (lit.encode("utf-8"), lit.encode("utf-16-le"), lit.encode("utf-16-be"))):
            hits.append(p.pattern)
    return hits


def scan(tree: Path, extra: list[str] | None = None) -> list[tuple[str, list[str]]]:
    """Semua (jalur, pola) yang masih bocor di sebuah folder; jalur berkas ikut diperiksa."""
    pats = leak_patterns(extra)
    found = []
    for path in sorted(tree.rglob("*")):
        rel = path.relative_to(tree).as_posix()
        hits = [p.pattern for p in pats if p.search(rel)]
        if path.is_file():
            hits += leaks_in_bytes(path.read_bytes(), pats)
        hits = [h for h in hits if rel not in LEAK_ALLOWED.get(h, ())]
        if hits:
            found.append((rel, sorted(set(hits))))
    return found


def source_files(worktree: bool, ref: str) -> dict[str, bytes]:
    """Isi repo menurut git: commit `ref`, atau berkas kerja (terlacak + baru yang tidak diabaikan)."""
    files: dict[str, bytes] = {}
    if not worktree:
        raw = subprocess.run(["git", "archive", "--format=tar", ref], cwd=ROOT, capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
            for m in tar.getmembers():
                if m.isfile():
                    files[m.name] = tar.extractfile(m).read()
        return files
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                         capture_output=True, check=True).stdout
    for rel in sorted(set(out.decode("utf-8").split("\0")) - {""}):
        p = ROOT / rel
        if p.is_file():
            files[rel] = p.read_bytes()
    return files


def write_zip(tree: Path, target: Path, prefix: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(tree.rglob("*")):
            if path.is_file():
                info = zipfile.ZipInfo(f"{prefix}/{path.relative_to(tree).as_posix()}", date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, path.read_bytes())


README_SECTION = re.compile(r"## Penulis dan sitasi\r?\n.*?(?=\r?\n## )", re.S)  # git archive di Windows: CRLF


def build_anon(files: dict[str, bytes], extra: list[str]) -> tuple[Path, list[str], list[str]]:
    tree = OUT / NAME
    if tree.exists():
        shutil.rmtree(tree)
    dropped, changed = [], []
    for rel, data in files.items():
        if excluded(rel, EXCLUDE):
            dropped.append(rel)
            continue
        if is_text(data):
            text = data.decode("utf-8")
            if rel == "README.md":
                text = README_SECTION.sub("## Penulis\n\nDisembunyikan untuk penelaahan buta ganda.\n", text)
                text = text.replace("[`CLAUDE.md`](CLAUDE.md)", "catatan kerja internal (tidak disertakan)")
            new = anonymize_text(text, extra)
            if new != text:
                changed.append(rel)
            data = new.encode("utf-8")
        dest = tree / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return tree, dropped, changed


def build_nonblind(files: dict[str, bytes]) -> Path:
    tree = OUT / "_nonblind_tree"
    if tree.exists():
        shutil.rmtree(tree)
    for rel, data in files.items():
        if excluded(rel, EXCLUDE_NONBLIND):
            continue
        dest = tree / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    up = OUT / "zenodo_nonblind_upload"
    up.mkdir(parents=True, exist_ok=True)
    target = up / "aksara-jawa-ocr.zip"
    write_zip(tree, target, "aksara-jawa-ocr")
    shutil.rmtree(tree)
    return target


ANON_README = f"""# {TITLE} (anonymized for review)

This record holds an anonymized copy of the code repository that accompanies the manuscript under double-anonymized
review. Author names, affiliations, user names, host names and the repository address were replaced with
"{TOKEN}" or removed; internal working notes and earlier manuscript versions were left out.

Contents of `{NAME}.zip`: source code (`src/`, `scripts/`, `tests/`, `notebooks/`), the released recognizer weights
(`weights/`, CC BY-NC 4.0), the *Kajawen* line sets with their labels and model readings (`kajawen-lines/`;
transcriptions CC BY-SA 4.0, page scans public domain, tooling MIT), per-line scores on NusaAksara without its text or
images (`docs/scores/`), and summaries of every analysis reported in the manuscript (`out/`). NusaAksara images and
labels (non-commercial licence) and the training corpus are not redistributed; they are rebuilt or obtained as described
in the repository README.
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--worktree", action="store_true", help="pakai berkas kerja, bukan commit")
    ap.add_argument("--scan", type=Path, help="hanya pindai folder ini")
    ap.add_argument("--no-nonblind", action="store_true", help="lewati paket Zenodo publik")
    args = ap.parse_args()
    extra = extra_terms()

    if args.scan:
        found = scan(args.scan, extra)
        for rel, hits in found:
            print(f"BOCOR {rel}: {', '.join(hits)}")
        print(f"{len(found)} berkas bocor")
        return 1 if found else 0

    files = source_files(args.worktree, args.ref)
    tree, dropped, changed = build_anon(files, extra)
    print(f"sumber: {'berkas kerja' if args.worktree else args.ref}, {len(files)} berkas; "
          f"dibuang {len(dropped)}, diganti isinya {len(changed)}", flush=True)
    found = scan(tree, extra)
    for rel, hits in found:
        print(f"BOCOR {rel}: {', '.join(hits)}")
    if found:
        print(f"GAGAL: {len(found)} berkas masih memuat identitas")
        return 1
    print("pindai kebocoran: 0 temuan", flush=True)

    zpath = OUT / f"{NAME}.zip"
    write_zip(tree, zpath, NAME)
    with zipfile.ZipFile(zpath) as z:     # nama entri zip juga diperiksa
        bad = [n for n in z.namelist() if any(p.search(n) for p in leak_patterns(extra))]
    if bad:
        print("GAGAL: nama entri zip bocor:", bad[:5])
        return 1
    up = OUT / "zenodo_anon_upload"
    if up.exists():
        shutil.rmtree(up)
    up.mkdir(parents=True)
    shutil.copy2(zpath, up / zpath.name)
    (up / "README_ANON.md").write_text(ANON_README, encoding="utf-8")
    meta = {
        "upload_type": "software",
        "title": f"[Anonymized for review] {TITLE}",
        "creators": [{"name": "Anonymous"}],
        "description": ("<p>Anonymized code, recognizer weights and <i>Kajawen</i> line sets accompanying a manuscript "
                        "under double-anonymized review. Author information will be added after review.</p>"),
        "keywords": ["Javanese script", "optical character recognition", "connectionist temporal classification",
                     "CRNN", "synthetic data", "transliteration"],
        "access_right": "open",
        "language": "eng",
    }
    mtext = json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
    if any(p.search(mtext) for p in leak_patterns(extra)) or any(p.search(ANON_README) for p in leak_patterns(extra)):
        print("GAGAL: metadata anonim bocor")
        return 1
    (OUT / "zenodo_anon_metadata.json").write_text(mtext, encoding="utf-8")
    sizes = {zpath.name: zpath.stat().st_size}
    if not args.no_nonblind:
        nb = build_nonblind(files)
        sizes[nb.name] = nb.stat().st_size
    for k, v in sizes.items():
        print(f"{k}: {v / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
